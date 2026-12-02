#!/usr/bin/env python3
"""Background refinement of a finished layered splat (config block object_layers.bg_refine). gsplat venv, GPU (+ the Difix venv).

Background = gaussians farther than near_m (horizontally) from every training camera, above the floor band (min_h) and outside
every evidence object box (+ object_pad_m): shelves, desks, walls the robot only saw from far away / at grazing angles, where
the splat is spiky, smeared and hazy from any other viewpoint. Objects, the floor and everything near the path are untouched.

  smooth  (1) needle clamp: s_max / s_mid > needle_ratio -> needle_target (footprint in the plane of the two largest axes kept,
          as needle_fix.py clamp); (2) haze: opacity < haze_op and training blend weight < haze_keep_w -> removed; (3) SH damping:
          gaussians only ever seen at grazing incidence (flat: s_min / s_mid < grazing_flat, and |cos(normal, view)| < cos
          grazing_deg in every training view that draws them) or in fewer than min_views views keep their base colour and
          sh_damp x their view-dependent (SH >= 1) part -- the rainbow / smear an off-path viewer sees is SH extrapolated
  difix   diffusion novel-view distillation (NVIDIA Difix, reference-conditioned, $DIFIX_VENV; non-commercial research licence):
          virtual cameras near the trajectory, raised (heights) and turned outwards towards the background (yaw from the room
          centre outwards + jitter, pitched down by pitches); views whose opaque pixels are mostly background (min_view_bg) are
          rendered, cleaned by Difix (reference = nearest training frame looking the same way) and distilled back by a short
          viewer-exact fine-tune of the BACKGROUND rows only (all other rows frozen): every step a real training frame, with
          probability pseudo_prob a pseudo view at pseudo_weight. A pseudo pixel is supervised only where the render is opaque
          (min_alpha), drawn by background gaussians (min_bg_share of its blend weight) and Difix did not repaint it
          (|blur(fixed) - blur(render)| <= max_lowfreq_change): sharpening / de-hazing only, no new content.
          Also writes <work>/bg_eval (a COLMAP text dataset of n_eval_views different background-facing cameras, black
          placeholder images) for before / after montages.

  bg_refine.py --ply IN --out OUT --dir <layers dir> --dataset TRAIN --sim3-json S --cfg-json <dir>/config.json --work W
               [--steps smooth difix] [--set key=value ...]
Writes <OUT>_bgref.json (counts, view stats, curve).
"""
from __future__ import annotations
import argparse, glob, json, os, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
C0 = 0.28209479177387814
DEF = dict(enable=False, near_m=1.0, min_h=0.06, object_pad_m=0.25,
           needle_ratio=4.0, needle_target=2.5, haze_op=0.05, haze_keep_w=0.1, grazing_deg=75.0, grazing_flat=0.5, sh_damp=0.25, min_views=2,
           stats_every=1, difix=True, n_views=64, heights=[0.45, 0.9, 1.4], pitches=[0.0, 15.0, 30.0], offset_m=0.6, yaw_jitter_deg=50.0,
           min_view_bg=0.3, rounds=2, iters_per_round=1000, pseudo_prob=0.3, pseudo_weight=0.5, min_alpha=0.9, max_lowfreq_change=0.05,
           blur_px=4.0, min_bg_share=0.9, min_valid=0.1, display_scale="1.5:4", eval_display_scale=1.8, lr_mult=1.0, means_lr=1.6e-5,
           opacity_lr=0.025, ssim_lambda=0.2, warmup=200, timestep=199, n_eval_views=12, seed=0, log_every=250)


def sim3(path):
    j = json.load(open(path)); return float(j["scale"]), np.array(j["R"]), np.array(j["t"])


def quat_to_mat_t(q):
    import torch
    q = torch.nn.functional.normalize(q, dim=1); w, x, y, z = q.unbind(1)
    return torch.stack([torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                        torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                        torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], 1)


def bg_mask(a, cfg, means, fr, s, R, t):
    """-> bool (N,) background rows, floor (n, d) metric, e1, e2, camera centres (metric)."""
    from scipy.spatial import cKDTree
    from object_layers import Frame
    ej = json.load(open(os.path.join(a.dir, "evidence.json"))); n = np.asarray(ej["floor"]["n"], float); d = float(ej["floor"]["d"])
    e1 = np.cross(n, [1.0, 0, 0]); e1 = e1 if np.linalg.norm(e1) > 0.3 else np.cross(n, [0, 1.0, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)
    Xm = s * means @ R.T + t; h = Xm @ n + d
    Cm = np.stack([c2w[:3, 3] for _, _, c2w in fr]) @ R.T * s + t
    dist = cKDTree(np.stack([Cm @ e1, Cm @ e2], 1)).query(np.stack([Xm @ e1, Xm @ e2], 1))[0]
    ob = np.zeros(len(Xm), bool); pad = cfg["object_pad_m"]
    for f in sorted(glob.glob(os.path.join(a.dir, "ev", "obj*.npz"))):
        z = np.load(f); fo = Frame(z["fr_c0"], z["fr_a1"], z["fr_a2"], z["fr_n"], float(z["fr_d"])); half = np.asarray(z["half"], float); hm = float(z["hmax"])
        L = fo.loc(Xm); ob |= (np.abs(L[:, 0]) < half[0] + pad) & (np.abs(L[:, 1]) < half[1] + pad) & (L[:, 2] > -0.05) & (L[:, 2] < hm + pad)
    return (dist > cfg["near_m"]) & (h > cfg["min_h"]) & ~ob, dict(n=n, d=d, e1=e1, e2=e2, Cm=Cm, objects=int(ob.sum()), near=int((dist <= cfg["near_m"]).sum()))


def view_stats(p, fr, deg, dev, every=1):
    """per gaussian over the training frames: max blend weight, #views drawing it (w > 1/255), max |cos(smallest axis, view dir)|
    over those views, flatness s_min / s_mid."""
    import torch
    from clean_haze import make_raster
    from finetune_ply_viewer import cam_args, to_t
    Rr = make_raster(1.8); N = len(p["means"])
    mx = torch.zeros(N, device=dev); nv = torch.zeros(N, dtype=torch.int32, device=dev); cm = torch.zeros(N, device=dev)
    sc = p["scales"].exp(); o = sc.argsort(1); Rm = quat_to_mat_t(p["quats"])
    nmin = torch.gather(Rm, 2, o[:, None, :1].expand(-1, 3, 1))[..., 0]; ss = torch.gather(sc, 1, o); flat = ss[:, 0] / ss[:, 1].clamp_min(1e-12)
    t0 = time.time()
    with torch.no_grad():
        for i, (name, cam, c2w) in enumerate(fr[::max(1, every)]):
            w2c = to_t(np.linalg.inv(c2w), dev); Rr.render(p, w2c, *cam_args(cam), sh_degree=0)
            gid, _, w = Rr.pairs; mx.scatter_reduce_(0, gid, w, "amax")
            vis = torch.zeros(N, dtype=torch.bool, device=dev); vis[gid[w > 1 / 255]] = True; g = torch.nonzero(vis)[:, 0]; nv[g] += 1
            cp = to_t(c2w[:3, 3], dev); dv = torch.nn.functional.normalize(p["means"][g] - cp, dim=1)
            cm.scatter_reduce_(0, g, (nmin[g] * dv).sum(1).abs(), "amax")
            if i % 100 == 0:
                print(f"[bgref] view stats {i}/{len(fr[::max(1, every)])} ({time.time() - t0:.0f}s)", flush=True)
    return {k: v.cpu().numpy() for k, v in dict(train_max_w=mx, nviews=nv, cos_max=cm, flat=flat).items()}


def smooth(cfg, p, bg, st, info):
    import torch
    dev = p["means"].device; bgt = torch.tensor(bg, device=dev)
    op = torch.sigmoid(p["opacities"]); sc = p["scales"].exp(); o = sc.argsort(1); ss = torch.gather(sc, 1, o); A, B = ss[:, 2], ss[:, 1]
    r = float(cfg["needle_target"]); nd = bgt & (A / B.clamp_min(1e-12) > cfg["needle_ratio"]) & (op >= 0.02)
    ab = A * B; A2, B2 = torch.sqrt(ab * r), torch.sqrt(ab / r)
    ss2 = ss.clone(); ss2[nd, 2] = A2[nd]; ss2[nd, 1] = torch.maximum(B2[nd], B[nd]); sc2 = torch.empty_like(sc).scatter_(1, o, ss2)
    p["scales"] = torch.where(nd[:, None], sc2.log(), p["scales"])
    tw = torch.tensor(st["train_max_w"], device=dev); nv = torch.tensor(st["nviews"], device=dev); cm = torch.tensor(st["cos_max"], device=dev); fl = torch.tensor(st["flat"], device=dev)
    graz = bgt & (((fl < cfg["grazing_flat"]) & (cm < float(np.cos(np.radians(cfg["grazing_deg"]))))) | (nv < cfg["min_views"]))
    if p["shN"].shape[1]:
        p["shN"] = torch.where(graz[:, None, None], p["shN"] * cfg["sh_damp"], p["shN"])
    haze = bgt & (op < cfg["haze_op"]) & (tw < cfg["haze_keep_w"])
    info.update(needles=int(nd.sum()), sh_damped=int(graz.sum()), sh_damped_grazing=int((bgt & (fl < cfg["grazing_flat"]) & (cm < float(np.cos(np.radians(cfg["grazing_deg"]))))).sum()),
                sh_damped_fewviews=int((bgt & (nv < cfg["min_views"])).sum()), haze_removed=int(haze.sum()))
    keep = ~haze
    print("[bgref] smooth " + json.dumps(info), flush=True)
    return {k: v[keep] for k, v in p.items()}, keep.cpu().numpy()


def make_views(cfg, geo, s, R, t, n_views, seed, cam):
    """background-facing virtual cameras -> [(name, cam, c2w dataset frame)] (metric construction, see the module docstring)."""
    rng = np.random.default_rng(seed); n, d, e1, e2, Cm = geo["n"], geo["d"], geo["e1"], geo["e2"], geo["Cm"]
    F = Cm - (Cm @ n + d)[:, None] * n; c0 = F.mean(0); out = []
    for k in range(n_views):
        b = F[rng.integers(len(F))]; ang = rng.uniform(0, 2 * np.pi); rr = cfg["offset_m"] * np.sqrt(rng.uniform())
        b = b + rr * (np.cos(ang) * e1 + np.sin(ang) * e2); hgt = float(rng.choice(cfg["heights"])); C = b + hgt * n
        ow = b - c0; ow = ow - (ow @ n) * n; yaw = np.arctan2(ow @ e2, ow @ e1) if np.linalg.norm(ow) > 0.2 else rng.uniform(-np.pi, np.pi)
        yaw += np.radians(rng.uniform(-cfg["yaw_jitter_deg"], cfg["yaw_jitter_deg"])); hz = np.cos(yaw) * e1 + np.sin(yaw) * e2
        pk = np.radians(float(rng.choice(cfg["pitches"]))); f = np.cos(pk) * hz - np.sin(pk) * n
        right = np.cross(f, n); right /= np.linalg.norm(right); down = np.cross(f, right); Rm = np.stack([right, down, f], 1)
        c2w = np.eye(4); c2w[:3, :3] = R.T @ Rm; c2w[:3, 3] = R.T @ (C - t) / s
        out.append((f"bgv_{seed}_{k:03d}.png", cam, c2w))
    return out


def write_dataset(path, views, cameras_txt):
    from PIL import Image
    from make_pseudo_views import rot2quat, write_images
    s0 = os.path.join(path, "sparse", "0"); os.makedirs(s0, exist_ok=True); os.makedirs(os.path.join(path, "images"), exist_ok=True)
    open(os.path.join(s0, "cameras.txt"), "w").writelines(open(cameras_txt)); open(os.path.join(s0, "points3D.txt"), "w").close()
    cid = int([ln for ln in open(cameras_txt) if ln.strip() and not ln.startswith("#")][0].split()[0]); rows = []
    for k, (nm, cam, c2w) in enumerate(views):
        Rc = c2w[:3, :3]; rows.append((k + 1, rot2quat(Rc.T), -Rc.T @ c2w[:3, 3], cid, nm))
    write_images(os.path.join(s0, "images.txt"), rows)
    W, H = [int(x) for x in [ln for ln in open(cameras_txt) if ln.strip() and not ln.startswith("#")][0].split()[2:4]]
    for _, _, _, _, nm in rows:
        Image.fromarray(np.zeros((H, W, 3), np.uint8)).save(os.path.join(path, "images", nm))


def share_params(p, bgt):
    import torch
    q = dict(p); q["sh0"] = ((bgt.float() - 0.5) / C0)[:, None, None].expand(-1, 1, 3).contiguous(); q["shN"] = torch.zeros_like(p["shN"])
    return q


def difix_distill(a, cfg, p, bg, geo, s, R, t, fr, deg, dev, info):
    import torch
    from finetune_ply_viewer import ViewerRaster, cam_args, to_t, save_png
    from refine_poses_gsplat import load_rgb, psnr, ssim
    from diffix_refine import make_masks, nearest_train, run_difix
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
    bgt = torch.tensor(bg, device=dev); cam0 = fr[0][1]
    cams_txt = os.path.join(a.dataset, "sparse", "0", "cameras.txt")
    write_dataset(os.path.join(a.work, "bg_eval"), make_views(cfg, geo, s, R, t, cfg["n_eval_views"], 1000 + cfg["seed"], cam0), cams_txt)
    dfx_py = a.difix_python
    if not cfg["difix"] or not dfx_py or not os.path.exists(dfx_py):
        info["difix"] = f"skipped (difix {cfg['difix']}, python {dfx_py})"; print("[bgref] " + info["difix"], flush=True); return p
    rgb = {n_: load_rgb(os.path.join(a.dataset, "images", n_), dev) for n_, _, _ in fr}
    centres = np.stack([c[:3, 3] for _, _, c in fr]); scene_scale = float(np.linalg.norm(centres - centres.mean(0), axis=1).max()) * 1.1
    params = torch.nn.ParameterDict({k: torch.nn.Parameter(v.clone()) for k, v in p.items()})
    lr = {"means": cfg["means_lr"] * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": cfg["opacity_lr"], "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
    lr = {k: v * cfg["lr_mult"] for k, v in lr.items()}
    opt = torch.optim.Adam([{"params": [params[k]], "lr": lr[k], "name": k} for k in params], eps=1e-15)
    rs = [float(x) for x in str(cfg["display_scale"]).split(":")]; r_eval = float(cfg["eval_display_scale"])
    raster = ViewerRaster("ss352", "exact", display_scale=r_eval)
    trs = [(n_, cam, c2w) for n_, cam, c2w in fr][::max(1, len(fr) // 30)]
    train = [(n_, c) for n_, _, c in fr]

    def ev_psnr():
        with torch.no_grad():
            raster.r = r_eval
            return round(float(np.mean([psnr(raster.render({k: v.detach() for k, v in params.items()}, to_t(np.linalg.inv(c2w), dev), *cam_args(cam), sh_degree=deg)[0],
                                             rgb[n_].float() / 255) for n_, cam, c2w in trs])), 3)

    def loss_of(img, gt):
        return (1 - cfg["ssim_lambda"]) * (img - gt).abs().mean() + cfg["ssim_lambda"] * (1 - ssim(img.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None]))
    cand = make_views(cfg, geo, s, R, t, cfg["n_views"], cfg["seed"], cam0); log = dict(rounds=[], curve=[dict(step=0, train_psnr=ev_psnr())])
    print(f"[bgref] difix: {int(bg.sum())} trainable background rows of {len(bg)}; {len(cand)} candidate views; train psnr {log['curve'][0]['train_psnr']}", flush=True)
    step, total, t0 = 0, cfg["rounds"] * cfg["iters_per_round"], time.time(); views = None
    for rnd in range(cfg["rounds"]):
        W = os.path.join(a.work, f"round{rnd}"); pseudo = []; st = []
        with torch.no_grad():
            raster.r = r_eval; cur = {k: v.detach() for k, v in params.items()}; shp = share_params(cur, bgt); keepv = []
            for nm, cam, c2w in (views if views is not None else cand):
                w2c = to_t(np.linalg.inv(c2w), dev); img, al, _ = raster.render(cur, w2c, *cam_args(cam), sh_degree=deg)
                sh_, _, _ = raster.render(shp, w2c, *cam_args(cam), sh_degree=0); share = sh_.mean(-1) / al.clamp_min(1e-6)
                vb = float(((al >= cfg["min_alpha"]) & (share >= cfg["min_bg_share"])).float().mean())
                if views is None and vb < cfg["min_view_bg"]:
                    continue
                keepv.append((nm, cam, c2w)); save_png(os.path.join(W, "render", nm), img)
                np.save(os.path.join(W, "render", nm[:-4] + "_aux.npy"), torch.stack([al, share]).half().cpu().numpy())
            views = keepv if views is None else views
        if not views:
            info["difix"] = "no background-facing view passed min_view_bg"; print("[bgref] " + info["difix"], flush=True); break
        run_difix(argparse.Namespace(difix_python=dfx_py, timestep=cfg["timestep"]), os.path.join(W, "render"), os.path.join(W, "fixed"),
                  {nm: os.path.join(a.dataset, "images", nearest_train(c2w, train)) for nm, _, c2w in views})
        mk_args = argparse.Namespace(blur_px=cfg["blur_px"], min_alpha=cfg["min_alpha"], max_lowfreq_change=cfg["max_lowfreq_change"])
        for nm, cam, c2w in views:
            ren = load_rgb(os.path.join(W, "render", nm), dev).float() / 255; fix = load_rgb(os.path.join(W, "fixed", nm), dev).float() / 255
            aux = torch.from_numpy(np.load(os.path.join(W, "render", nm[:-4] + "_aux.npy")).astype(np.float32)).to(dev)
            m, s_ = make_masks(mk_args, ren, fix, aux[0]); m &= aux[1] >= cfg["min_bg_share"]; s_["kept"] = float(m.float().mean()); st.append(s_)
            save_png(os.path.join(W, "mask", nm), m.float()[..., None].expand(-1, -1, 3))
            if s_["kept"] >= cfg["min_valid"]:
                pseudo.append((nm, cam, c2w, fix.half(), m))
        rr_ = dict(round=rnd, views=len(views), used=len(pseudo), kept_mean=round(float(np.mean([x["kept"] for x in st])), 4) if st else None,
                   hf_change_mean=round(float(np.mean([x["hf_change"] for x in st])), 5) if st else None)
        log["rounds"].append(rr_); print("[bgref] round " + json.dumps(rr_), flush=True)
        order = []
        for _ in range(cfg["iters_per_round"]):
            step += 1; wu = min(1.0, step / cfg["warmup"]) if cfg["warmup"] > 0 else 1.0
            for g in opt.param_groups:
                g["lr"] = lr[g["name"]] * wu * ((0.1) ** (step / total) if g["name"] == "means" else 1.0)
            if len(rs) == 2:
                raster.r = float(np.exp(np.random.uniform(np.log(rs[0]), np.log(rs[1]))))
            is_p = bool(pseudo) and np.random.rand() < cfg["pseudo_prob"]
            if is_p:
                nm, cam, c2w, fix, m = pseudo[np.random.randint(len(pseudo))]
            else:
                if not order:
                    order = list(np.random.permutation(len(fr)))
                nm, cam, c2w = fr[int(order.pop())]
            img = raster.render(params, to_t(np.linalg.inv(c2w), dev), *cam_args(cam), sh_degree=deg)[0]
            if is_p:
                gt = torch.where(m[..., None], fix.float(), img.detach()); loss = cfg["pseudo_weight"] * loss_of(img, gt)
            else:
                gt = rgb[nm].float() / 255; loss = loss_of(img, gt)
            opt.zero_grad(set_to_none=True); loss.backward()
            for prm in params.values():
                if prm.grad is not None:
                    prm.grad[~bgt] = 0; prm.grad[~torch.isfinite(prm.grad)] = 0
            opt.step()
            if step % cfg["log_every"] == 0 or step == 1:
                print(f"[bgref] step {step:5d} {'P' if is_p else 'R'} loss {loss.item():.4f} psnr {psnr(img.detach(), gt):.2f} "
                      f"mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G ({time.time() - t0:.0f}s)", flush=True)
        log["curve"].append(dict(step=step, train_psnr=ev_psnr())); print(f"[bgref] eval {log['curve'][-1]}", flush=True)
    info["difix"] = log
    return {k: v.detach() for k, v in params.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ply", required=True); ap.add_argument("--out", required=True); ap.add_argument("--dir", required=True)
    ap.add_argument("--dataset", required=True); ap.add_argument("--sim3-json", required=True); ap.add_argument("--cfg-json", default=None)
    ap.add_argument("--work", required=True); ap.add_argument("--steps", nargs="*", default=["smooth", "difix"])
    ap.add_argument("--difix-python", default=os.path.join(os.environ.get("DIFIX_VENV", ""), "bin", "python"))
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. near_m=1.5 rounds=1 (values parsed as JSON)")
    a = ap.parse_args()
    import torch
    from finetune_ply_viewer import load_ply, save_ply, sh_deg, frames
    cj = json.load(open(a.cfg_json)) if a.cfg_json and os.path.exists(a.cfg_json) else {}
    cfg = dict(DEF, **(cj.get("bg_refine") or {}))
    for kv in a.set:
        k, v = kv.split("=", 1)
        try:
            cfg[k] = json.loads(v)
        except json.JSONDecodeError:
            cfg[k] = v
    os.makedirs(a.work, exist_ok=True); dev = "cuda"; s, R, t = sim3(a.sim3_json)
    vert, p = load_ply(a.ply, dev); N = len(p["means"]); deg = sh_deg(p); fr = frames(a.dataset, 0, "all")
    bg, geo = bg_mask(a, cfg, p["means"].cpu().numpy().astype(np.float64), fr, s, R, t)
    info = dict(ply=a.ply, rows_in=N, background=int(bg.sum()), object_zone=geo["objects"], near_path=geo["near"], steps=a.steps, cfg=cfg)
    print(f"[bgref] {a.ply}: {N} rows, background {int(bg.sum())} ({bg.mean():.1%}), object zones {geo['objects']}, near the path {geo['near']}", flush=True)
    src = np.arange(N)
    if "smooth" in a.steps:
        t0 = time.time(); st = view_stats(p, fr, deg, dev, cfg["stats_every"]); ii = {}
        p, keep = smooth(cfg, p, bg, st, ii); bg = bg[keep]; src = src[keep]; ii["seconds"] = round(time.time() - t0); info["smooth"] = ii
    if "difix" in a.steps:
        t0 = time.time(); ii = {}; p = difix_distill(a, cfg, p, bg, geo, s, R, t, fr, deg, dev, ii); ii["seconds"] = round(time.time() - t0); info["difix"] = ii
    save_ply(a.out, vert.data[src], p); info.update(rows_out=int(len(p["means"])), out=a.out)
    json.dump(info, open(os.path.splitext(a.out)[0] + "_bgref.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print("BG_REFINE " + json.dumps({k: v for k, v in info.items() if k not in ("cfg",)}, default=str)[:3000], flush=True)


if __name__ == "__main__":
    main()
