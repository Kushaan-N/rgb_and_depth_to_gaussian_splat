#!/usr/bin/env python3
"""Scene-level cleanup of a composed layered splat (after compose + floaters, before the needle clamp). gsplat venv, GPU.
Config blocks object_layers.floor_rebuild and object_layers.bg_clean; rows inserted by compose (meshes, floor under objects:
the last --protect-tail rows) are never touched.

  floor  (A) the free floor (LiDAR floor cells of the floor map, minus everything LiDAR / detection says stands there, padded
         by obj_pad_m / box_pad_m) gets a flat opaque surfel layer on the measured plane: one disc per map cell (+ a coarser
         backing layer, opaque at a distance where the fine discs go sub-pixel), colour from the multi-view floor texture of
         make_lidar_ibr_views.py (cells no camera saw: the inpainted texture / a smooth continuation of the seen floor).
           mode replace   every splat gaussian of the floor band (-band_below_m .. band_above_m) over those cells goes
           mode underlay  only the band's non-surface gaussians go (thin, semi-transparent, tilted, needles); the clean flat
                          opaque ones stay ON the disc layer (the discs sit backing_inset_m below them)
         plus the haze just above the band (band_above_m .. haze_h_m): semi-transparent (< haze_op), rainbow (SH swing >
         haze_vd) or needle (> haze_aniso) gaussians that are not near a LiDAR return above the floor and carry less than
         haze_keep_w training blend weight. Then a short fit on the training frames through the viewer's rasteriser (sort
         dual): the discs' colour (cells a camera saw; tex_lambda keeps them near the texture) and, with fit_sh, the SH of the
         kept floor-zone gaussians with an elevated-view penalty (up_lambda: from directions up_elev_deg..90 deg above the
         floor their colour must equal their base colour -- the rainbow an elevated viewer sees is SH extrapolated to
         directions no training camera had).
  bg     (B) far from the training trajectory (horizontal distance to every training camera > far_m) halo-style cleanup of
         everything that is not protected: semi-transparent (< op_min), rainbow (> vd_max), needle (> aniso_max) and isolated
         (< iso_k opaque neighbours within iso_m) gaussians with training blend weight < keep_w. Measured per region
         (region_m tiles of the floor plane): training frames (every `every`-th) rendered before / after removing that
         region's candidates; a region whose frames lose more than region_budget_db steps down through step_w (stricter
         weight limits), and is skipped when even the last level is over budget.

  scene_clean.py --ply IN --out OUT --dir <layers dir> --map <floor_map_inpainted.npz> --dataset TRAIN --cloud C --sim3-json S
                 --cfg-json <dir>/config.json --protect-tail K [--steps floor bg] [--stats IN_trainw.npz] [--set floor.mode=replace]
Writes <OUT>_clean.json (counts, per-region checks, fit losses) and <OUT>_floor_cells.png (zone / seen / filled).
"""
from __future__ import annotations
import argparse, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
C0 = 0.28209479177387814
DEF_FLOOR = dict(enable=False, discs=True, mode="underlay", obj_pad_m=0.06, box_pad_m=0.05, unseen_reach_m=0.0, fill_robust_z=3.0, band_below_m=0.04, band_above_m=0.02,
                 keep_op=0.5, keep_flat=0.3, keep_cos=0.85, keep_aniso=4.0, keep_vd=10.0, haze_h_m=0.30, haze_op=0.25, haze_vd=0.35,
                 haze_aniso=6.0, haze_keep_w=2.0, lidar_m=0.03, disc_sigma=0.7, disc_thick_m=0.0008, disc_opacity=0.99, disc_inset_m=0.0,
                 backing_m=0.04, backing_sigma=0.6, backing_inset_m=0.002, backing_opacity=0.995, fit_iters=1500, fit_lr=2.5e-3, fit_sh=True,
                 up_lambda=1.0, up_elev_deg=30.0, up_samples=4, tex_lambda=0.05, display_scale=1.8)
DEF_BG = dict(enable=False, far_m=2.0, op_min=0.15, vd_max=0.4, aniso_max=8.0, iso_m=0.05, iso_k=2, iso_op=0.1, keep_w=0.25, step_w=[0.1, 0.03],
              region_m=2.0, region_budget_db=0.3, total_budget_db=0.1, every=4, min_h=0.03, display_scale=1.8)


def sim3(path):
    j = json.load(open(path)); return float(j["scale"]), np.array(j["R"]), np.array(j["t"])


def quat_to_mat(q):                                                         # (w, x, y, z)
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12); w, x, y, z = q.T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], 1)


def feats(p, s):
    """numpy per gaussian: opacity, needle ratio s_max/s_mid, flatness s_min/s_mid, SH swing (bands >= 1), smallest-axis
    direction (dataset frame), largest metric sigma."""
    sc = np.exp(p["scales"].cpu().numpy().astype(np.float64)); order = np.argsort(sc, 1); scs = np.take_along_axis(sc, order, 1)
    op = 1 / (1 + np.exp(-p["opacities"].cpu().numpy().astype(np.float64)))
    shn = p["shN"].cpu().numpy(); vd = np.sqrt((shn.astype(np.float64) ** 2).sum((1, 2)) / 3) if shn.shape[1] else np.zeros(len(op))
    Rm = np.empty((len(op), 3, 3)); q = p["quats"].cpu().numpy().astype(np.float64)
    for c0 in range(0, len(op), 1_000_000):
        Rm[c0:c0 + 1_000_000] = quat_to_mat(q[c0:c0 + 1_000_000])
    nmin = np.take_along_axis(Rm, order[:, None, :1].repeat(3, 1), 2)[..., 0]
    return dict(op=op, aniso=scs[:, 2] / np.maximum(scs[:, 1], 1e-12), flat=scs[:, 0] / np.maximum(scs[:, 1], 1e-12), vd=vd, nmin=nmin,
                smax=s * scs[:, 2])


def train_cams(dataset):
    from finetune_ply_viewer import frames
    return frames(dataset, 0, "all")


def get_tw(a, p, fr, deg, dev):
    from clean_haze import train_stats
    if a.stats and os.path.exists(a.stats):
        z = np.load(a.stats)
        if len(z["train_max_w"]) == len(p["means"]):
            return z["train_max_w"]
    st = train_stats(p, fr, deg, 1.8, dev)
    if a.stats:
        np.savez_compressed(a.stats, **st)
    return st["train_max_w"]


def box_cells(a, z, pad):
    """floor-map cells inside any evidence object box (+pad) of the layers dir (image + LiDAR detections)."""
    import glob
    from object_layers import Frame
    occ = z["occ"]; mc = float(z["cell"]); e1, e2, n, d = z["e1"], z["e2"], z["n"], float(z["d"]); x0, y0 = float(z["x0"]), float(z["y0"]); out = np.zeros_like(occ)
    for f in sorted(glob.glob(os.path.join(a.dir, "ev", "obj*.npz"))):
        q = np.load(f); fr = Frame(q["fr_c0"], q["fr_a1"], q["fr_a2"], q["fr_n"], float(q["fr_d"])); half = np.asarray(q["half"], float)
        c0 = np.asarray(q["fr_c0"], float); k = int(np.ceil((float(np.hypot(*half[:2])) + pad) / mc)) + 2
        i_, j_ = int((c0 @ e1 - x0) / mc), int((c0 @ e2 - y0) / mc)
        i0, i1, j0, j1 = max(0, i_ - k), min(occ.shape[0], i_ + k), max(0, j_ - k), min(occ.shape[1], j_ + k)
        if i0 >= i1 or j0 >= j1:
            continue
        gi, gj = np.meshgrid(np.arange(i0, i1), np.arange(j0, j1), indexing="ij"); gi, gj = gi.reshape(-1), gj.reshape(-1)
        Cm = ((gi + 0.5) * mc + x0)[:, None] * e1 + ((gj + 0.5) * mc + y0)[:, None] * e2 - d * n
        L = fr.loc(Cm); ins = (np.abs(L[:, 0]) < half[0] + pad) & (np.abs(L[:, 1]) < half[1] + pad)
        out[gi[ins], gj[ins]] = True
    return out


def smooth_extend(rgb, known, robust_z=0.0):
    """unknown cells: the known texture continued by growing box blurs (no streaks; plain floor colour far from the seen floor).
    robust_z > 0: only known cells whose luminance is within robust_z robust sigmas of the floor's median continue (a dark mat or
    an object's smeared pixels at the rim are not spread over the unseen floor)."""
    import cv2
    if robust_z > 0 and known.any():
        lum = rgb.mean(-1); med = float(np.median(lum[known])); mad = 1.4826 * float(np.median(np.abs(lum[known] - med))) + 1e-3
        src = known & (np.abs(lum - med) < robust_z * mad)
        known = src if src.sum() > 0.2 * known.sum() else known
    acc, w = rgb * known[..., None], known.astype(np.float32); out, wo = rgb.copy(), known.astype(np.float32).copy()
    for k in range(1, 11):
        sz = 2 * (2 ** k) + 1; b, bw = cv2.blur(acc, (sz, sz)), cv2.blur(w, (sz, sz)); m = (wo < 1e-3) & (bw > 1e-3)
        out[m] = b[m] / bw[m][:, None]; wo[m] = 1
    return out


def lidar_above(a, n, d, hmin):
    from plyfile import PlyData
    from scipy.spatial import cKDTree
    if not a.cloud or not os.path.exists(a.cloud):
        return None
    c = PlyData.read(a.cloud)["vertex"].data; L = np.stack([c["x"], c["y"], c["z"]], 1).astype(np.float64)
    L = L[np.unique(np.floor(L / 0.01).astype(np.int64), axis=0, return_index=True)[1]]; L = L[(L @ n + d) > hmin]
    return cKDTree(L) if len(L) else None


# ------------------------------------------------------------------------------------------------ A: floor
def floor_step(a, cfg, p, prot, tw, s, R, t, fr, deg, dev, info):
    import torch
    from scipy import ndimage
    from scipy.spatial.transform import Rotation
    z = dict(np.load(a.map)); mc = float(z["cell"]); e1, e2, n, d = z["e1"], z["e2"], z["n"], float(z["d"]); x0, y0 = float(z["x0"]), float(z["y0"])
    occ, obj, anym = z["occ"], z["obj"], z["any"]; hole = z.get("hole", np.zeros_like(occ)); G = occ.shape
    zone = occ & ~ndimage.binary_dilation(obj, iterations=max(1, int(round(cfg["obj_pad_m"] / mc))))
    zone &= ~box_cells(a, z, cfg["box_pad_m"])
    seen = anym | hole                                                      # texture from photos (or the object-floor inpainting)
    if cfg["unseen_reach_m"] > 0:
        far_ = ndimage.distance_transform_edt(~seen) * mc > cfg["unseen_reach_m"]; zone &= ~far_
    else:
        zone &= seen
    rgb = np.where(anym[..., None], z["rgb"], 0).astype(np.float32)
    if "rgb_filled" in z:
        rgb = np.where((hole & ~anym)[..., None], z["rgb_filled"], rgb)
    rgb = np.where((zone & ~seen)[..., None], smooth_extend(rgb, seen, cfg["fill_robust_z"]), rgb) if (zone & ~seen).any() else rgb
    Xm = s * p["means"].cpu().numpy().astype(np.float64) @ R.T + t; h = Xm @ n + d
    ci, cj = np.floor((Xm @ e1 - x0) / mc).astype(int), np.floor((Xm @ e2 - y0) / mc).astype(int)
    inb = (ci >= 0) & (ci < G[0]) & (cj >= 0) & (cj < G[1]); inz = np.zeros(len(h), bool); inz[inb] = zone[ci[inb], cj[inb]]; inz &= ~prot
    f = feats(p, s); nd = R.T @ n; cosn = np.abs(f["nmin"] @ nd)
    band = inz & (h > -cfg["band_below_m"]) & (h < cfg["band_above_m"])
    clean = (f["op"] >= cfg["keep_op"]) & (f["flat"] <= cfg["keep_flat"]) & (cosn >= cfg["keep_cos"]) & (f["aniso"] <= cfg["keep_aniso"]) & (f["vd"] <= cfg["keep_vd"])
    rm_band = band if cfg["mode"] == "replace" else band & ~clean
    up = inz & (h >= cfg["band_above_m"]) & (h < cfg["haze_h_m"])
    hz = up & ((f["op"] < cfg["haze_op"]) | (f["vd"] > cfg["haze_vd"]) | (f["aniso"] > cfg["haze_aniso"]))
    if tw is not None:
        hz &= tw < cfg["haze_keep_w"]
    lt = lidar_above(a, n, d, cfg["band_above_m"]) if hz.any() else None
    if lt is not None:
        ii = np.nonzero(hz)[0]; near = np.isfinite(lt.query(Xm[ii], distance_upper_bound=cfg["lidar_m"])[0]); hz[ii[near]] = False
        info["haze_lidar_kept"] = int(near.sum())
    rm = rm_band | hz
    tws = (lambda m: None if tw is None else dict(ge_005=int((m & (tw >= 0.05)).sum()), ge_03=int((m & (tw >= 0.3)).sum())))
    info.update(zone_m2=round(float(zone.sum()) * mc * mc, 2), zone_seen_m2=round(float((zone & seen).sum()) * mc * mc, 2), in_zone=int(inz.sum()),
                band=int(band.sum()), band_clean=int((band & clean).sum()), band_removed=int(rm_band.sum()), band_removed_tw=tws(rm_band),
                haze_candidates_h=int(up.sum()), haze_removed=int(hz.sum()), haze_removed_tw=tws(hz))
    print("[clean] floor " + json.dumps(info), flush=True)
    # ---- discs (dataset frame); fine cells + backing cells
    hi, hj = np.nonzero(zone) if cfg["discs"] else (np.zeros(0, int), np.zeros(0, int)); Rd = R.T @ np.stack([e1, e2, n], 1); q = Rotation.from_matrix(Rd).as_quat()   # local z = floor normal
    def cells(ii, jj, cell, inset):
        Cm = ((ii + 0.5) * cell + x0)[:, None] * e1 + ((jj + 0.5) * cell + y0)[:, None] * e2 - (d + inset) * n
        return (Cm - t) @ R / s
    bk = max(1, int(round(cfg["backing_m"] / mc))); bi, bj = hi // bk, hj // bk; key = bi * (G[1] // bk + 2) + bj
    uk, first, inv = np.unique(key, return_index=True, return_inverse=True); inv = inv.reshape(-1).astype(np.int64)
    cb = np.zeros((len(uk), 3)); np.add.at(cb, inv, rgb[hi, hj]); cb /= np.bincount(inv, minlength=len(uk))[:, None]
    Mf, Mb = len(hi), len(uk)
    means = np.concatenate([cells(hi, hj, mc, cfg["disc_inset_m"]), cells(bi[first], bj[first], bk * mc, cfg["backing_inset_m"])])
    sig = np.concatenate([np.full(Mf, cfg["disc_sigma"] * mc), np.full(Mb, cfg["backing_sigma"] * bk * mc)]) / s
    opa = np.concatenate([np.full(Mf, cfg["disc_opacity"]), np.full(Mb, cfg["backing_opacity"])])
    col = np.concatenate([rgb[hi, hj], cb]).astype(np.float32); dseen = np.concatenate([seen[hi, hj], np.zeros(Mb, bool)])
    # backing cells: fitted too where all their fine cells were seen
    sb = np.bincount(inv, weights=seen[hi, hj].astype(float), minlength=Mb) == np.bincount(inv, minlength=Mb); dseen[Mf:] = sb
    K = p["shN"].shape[1]; M = Mf + Mb
    add = {"means": torch.tensor(means, dtype=torch.float32, device=dev),
           "scales": torch.log(torch.tensor(np.stack([sig, sig, np.full(M, cfg["disc_thick_m"] / s)], 1), dtype=torch.float32, device=dev)),
           "quats": torch.tensor(np.array([q[3], q[0], q[1], q[2]]), dtype=torch.float32, device=dev).repeat(M, 1),
           "opacities": torch.tensor(np.log(opa / (1 - opa)), dtype=torch.float32, device=dev),
           "sh0": torch.tensor((col - 0.5) / C0, device=dev)[:, None], "shN": torch.zeros(M, K, 3, device=dev)}
    keep = torch.tensor(~rm, device=dev)
    pk = {k_: torch.cat([v_[keep], add[k_]]) for k_, v_ in p.items()}
    nk = int((~rm).sum()); info.update(discs=Mf, backing=Mb, removed=int(rm.sum()))
    # kept floor-zone gaussians whose SH get the elevated-view penalty (index in pk)
    fz = (inz & (h > -cfg["band_below_m"]) & (h < cfg["haze_h_m"]))[~rm]; fzi = np.nonzero(fz)[0]
    save_cells_png(a, zone, seen, anym)
    if cfg["fit_iters"] > 0:
        pk = fit_floor(cfg, pk, nk, M, dseen, col, fzi, nd, e1, e2, R, fr, deg, dev, a.dataset, info)
    prot_new = np.concatenate([prot[~rm], np.ones(M, bool)])
    return pk, prot_new, tw[~rm] if tw is not None else None, ~rm           # (discs appended after the kept rows)


def save_cells_png(a, zone, seen, anym):
    from PIL import Image
    im = np.zeros(zone.shape + (3,), np.uint8); im[zone & anym] = (200, 200, 200); im[zone & seen & ~anym] = (60, 160, 60); im[zone & ~seen] = (200, 80, 60)
    Image.fromarray(im).save(os.path.splitext(a.out)[0] + "_floor_cells.png")


def fit_floor(cfg, pk, nk, M, dseen, col, fzi, nd, e1, e2, R, fr, deg, dev, dataset, info):
    import torch
    from finetune_ply_viewer import ViewerRaster, cam_args, to_t
    from refine_poses_gsplat import load_rgb, ssim
    Rv = ViewerRaster("ss352", "exact", display_scale=cfg["display_scale"], sort="dual")
    di = torch.arange(nk, nk + M, device=dev); sh0d = torch.nn.Parameter(pk["sh0"][nk:].clone()); dmask = torch.tensor(dseen, device=dev)
    tgt = torch.tensor(col, device=dev); params = [sh0d]
    fzt = torch.tensor(fzi, device=dev, dtype=torch.long); use_sh = cfg["fit_sh"] and len(fzi) and pk["shN"].shape[1] > 0
    if use_sh:
        sh0f = torch.nn.Parameter(pk["sh0"][fzt].clone()); shNf = torch.nn.Parameter(pk["shN"][fzt].clone()); params += [sh0f, shNf]
    opt = torch.optim.Adam(params, lr=cfg["fit_lr"], eps=1e-15); rng = np.random.default_rng(0)
    ndt = torch.tensor(nd, dtype=torch.float32, device=dev)                 # floor normal (dataset frame), up
    ea, eb = (torch.tensor(R.T @ e, dtype=torch.float32, device=dev) for e in (e1, e2))
    from finetune_ply_viewer import eval_sh
    hist = []; t0 = time.time(); lo, lu = [], []
    for it in range(cfg["fit_iters"]):
        nm, cam, c2w = fr[rng.integers(len(fr))]; gt = load_rgb(os.path.join(dataset, "images", nm), dev).float() / 255
        sh0 = pk["sh0"].index_put((di,), sh0d)
        pp = dict(pk); pp["sh0"] = sh0
        if use_sh:
            pp["sh0"] = sh0.index_put((fzt,), sh0f); pp["shN"] = pk["shN"].index_put((fzt,), shNf)
        img = Rv.render(pp, to_t(np.linalg.inv(c2w), dev), *cam_args(cam), sh_degree=deg)[0]
        l_img = 0.8 * (img - gt).abs().mean() + 0.2 * (1 - ssim(img.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None]))
        l = l_img + (cfg["tex_lambda"] * ((C0 * sh0d[:, 0] + 0.5) - tgt).abs().mean() if M else 0.0)
        lup = torch.zeros((), device=dev)
        if use_sh and cfg["up_lambda"] > 0:
            k = min(len(fzi), 200_000); sel = torch.randint(0, len(fzi), (k,), device=dev)
            for _ in range(cfg["up_samples"]):
                el = torch.deg2rad(cfg["up_elev_deg"] + (90 - cfg["up_elev_deg"]) * torch.rand(k, 1, device=dev)); az = 2 * np.pi * torch.rand(k, 1, device=dev)
                dirs = -torch.sin(el) * ndt + torch.cos(el) * (torch.cos(az) * ea + torch.sin(az) * eb)      # eye above -> gaussian: downward
                vd_ = eval_sh(torch.zeros_like(sh0f[sel]), shNf[sel], dirs, deg, False) - 0.5    # view-dependent part only
                lup = lup + vd_.abs().mean() / cfg["up_samples"]
            l = l + cfg["up_lambda"] * lup
        opt.zero_grad(set_to_none=True); l.backward()
        if sh0d.grad is not None:
            sh0d.grad[~dmask] = 0
        opt.step(); lo.append(float(l_img)); lu.append(float(lup))
        if (it + 1) % 250 == 0:
            hist.append(dict(it=it + 1, l_img=round(float(np.mean(lo[-250:])), 5), l_up=round(float(np.mean(lu[-250:])), 5), s=round(time.time() - t0)))
            print("[clean] floor fit " + json.dumps(hist[-1]), flush=True)
    with torch.no_grad():
        pk["sh0"] = pk["sh0"].index_put((di,), sh0d.detach())
        if use_sh:
            pk["sh0"] = pk["sh0"].index_put((fzt,), sh0f.detach()); pk["shN"] = pk["shN"].index_put((fzt,), shNf.detach())
    info["fit"] = dict(hist=hist, sh_fitted=int(len(fzi)) if use_sh else 0)
    return pk


# ------------------------------------------------------------------------------------------------ B: background
def bg_step(a, cfg, p, prot, tw, s, R, t, fr, deg, dev, info):
    import torch
    from scipy.spatial import cKDTree
    from finetune_ply_viewer import ViewerRaster, cam_args, to_t
    from refine_poses_gsplat import load_rgb
    z = np.load(a.map); n, d, e1, e2 = z["n"], float(z["d"]), z["e1"], z["e2"]
    Xm = s * p["means"].cpu().numpy().astype(np.float64) @ R.T + t; h = Xm @ n + d
    Cc = np.stack([c2w[:3, 3] for _, _, c2w in fr]) @ R.T * s + t
    dist = cKDTree(np.stack([Cc @ e1, Cc @ e2], 1)).query(np.stack([Xm @ e1, Xm @ e2], 1))[0]
    far = (dist > cfg["far_m"]) & ~prot & (h > cfg["min_h"])
    f = feats(p, s); bad = (f["op"] < cfg["op_min"]) | (f["vd"] > cfg["vd_max"]) | (f["aniso"] > cfg["aniso_max"])
    op_ok = f["op"] >= cfg["iso_op"]; ii = np.nonzero(far)[0]
    tr = cKDTree(Xm[op_ok]); cnt = np.asarray(tr.query_ball_point(Xm[ii], cfg["iso_m"], return_length=True)) - op_ok[ii].astype(int)
    iso = np.zeros(len(h), bool); iso[ii] = cnt < cfg["iso_k"]
    cand0 = far & (bad | iso)
    info.update(far=int(far.sum()), bad=int((far & bad).sum()), isolated=int((far & iso).sum()), cand_any_w=int(cand0.sum()))
    rc = np.floor(np.stack([Xm @ e1, Xm @ e2], 1) / cfg["region_m"]).astype(np.int64); rid = rc[:, 0] * 100003 + rc[:, 1]
    levels = [cfg["keep_w"]] + [w for w in cfg["step_w"] if w < cfg["keep_w"]]
    twv = tw if tw is not None else np.zeros(len(h))
    Rv = ViewerRaster("ss352", "exact", display_scale=cfg["display_scale"], sort="depth"); sub = fr[:: cfg["every"]]
    gts = {}

    def psnrs(pp):
        out = []
        with torch.no_grad():
            for nm, cam, c2w in sub:
                if nm not in gts:
                    gts[nm] = (load_rgb(os.path.join(a.dataset, "images", nm), dev).float() / 255).half()
                img = Rv.render(pp, to_t(np.linalg.inv(c2w), dev), *cam_args(cam), sh_degree=deg)[0]
                out.append(float(-10 * torch.log10(((img - gts[nm].float()) ** 2).mean().clamp_min(1e-10))))
        return np.array(out)
    base = psnrs(p); rm = np.zeros(len(h), bool); regs = []
    for r in np.unique(rid[cand0]):
        inr = cand0 & (rid == r); res = dict(region=[int(r // 100003), int(r % 100003)], cand=int(inr.sum())); ok = False
        if inr.sum() < 50:
            continue
        for w in levels:
            m = inr & (twv < w)
            if not m.any():
                continue
            dp = base - psnrs({k_: v_[torch.tensor(~m, device=dev)] for k_, v_ in p.items()}); seen_ = dp > 1e-3
            loss = float(dp[seen_].mean()) if seen_.any() else 0.0
            res.setdefault("steps", []).append(dict(keep_w=w, removed=int(m.sum()), frames=int(seen_.sum()), loss_db=round(loss, 3), mean_all_db=round(float(dp.mean()), 4)))
            if loss <= cfg["region_budget_db"]:
                res["_mask"] = m; ok = True; res["chosen_w"] = w; res["_cost"] = float(dp.mean()); break
        res["applied"] = ok; regs.append(res); print("[clean] bg region " + json.dumps({k_: v_ for k_, v_ in res.items() if not k_.startswith("_")}), flush=True)
    # total budget (training frames, mean over all): regions taken cheapest per removed gaussian first until total_budget_db
    tot = 0.0
    for res in sorted((r_ for r_ in regs if r_["applied"]), key=lambda r_: r_["_cost"] / max(1, int(r_["_mask"].sum()))):
        if tot + res["_cost"] > cfg["total_budget_db"]:
            res["applied"] = False; res["over_total_budget"] = True; continue
        tot += res["_cost"]; rm |= res["_mask"]
    for res in regs:
        res.pop("_mask", None); res.pop("_cost", None)
    dp = base - psnrs({k_: v_[torch.tensor(~rm, device=dev)] for k_, v_ in p.items()}) if rm.any() else np.zeros(len(base))
    info.update(removed=int(rm.sum()), regions=regs, train_loss_db_all=round(float(dp.mean()), 4))
    print("[clean] bg " + json.dumps({k_: v_ for k_, v_ in info.items() if k_ != "regions"}), flush=True)
    keep = torch.tensor(~rm, device=dev)
    return {k_: v_[keep] for k_, v_ in p.items()}, prot[~rm], tw[~rm] if tw is not None else None, ~rm


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ply", required=True); ap.add_argument("--out", required=True); ap.add_argument("--dir", required=True)
    ap.add_argument("--map", required=True); ap.add_argument("--dataset", required=True); ap.add_argument("--cloud", default=None)
    ap.add_argument("--sim3-json", required=True); ap.add_argument("--cfg-json", default=None); ap.add_argument("--protect-tail", type=int, default=0)
    ap.add_argument("--steps", nargs="*", default=None, help="floor bg (default: the enabled config blocks)")
    ap.add_argument("--stats", default=None, help="training blend weights of --ply (clean_haze.py stats npz; computed + saved when missing)")
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. floor.mode=replace bg.far_m=2.5 (values parsed as JSON)")
    a = ap.parse_args()
    import torch
    from finetune_ply_viewer import load_ply, save_ply, sh_deg
    cj = json.load(open(a.cfg_json)) if a.cfg_json and os.path.exists(a.cfg_json) else {}
    cfg = {"floor": dict(DEF_FLOOR, **(cj.get("floor_rebuild") or {})), "bg": dict(DEF_BG, **(cj.get("bg_clean") or {}))}
    for kv in a.set:
        k, v = kv.split("=", 1); blk, key = k.split(".", 1)
        try:
            cfg[blk][key] = json.loads(v)
        except json.JSONDecodeError:
            cfg[blk][key] = v
    steps = a.steps if a.steps is not None else [k for k in ("floor", "bg") if cfg[k]["enable"]]
    dev = "cuda"; s, R, t = sim3(a.sim3_json); vert, p = load_ply(a.ply, dev); N = len(p["means"]); deg = sh_deg(p)
    prot = np.zeros(N, bool); prot[N - a.protect_tail:] = a.protect_tail > 0
    fr = train_cams(a.dataset); tw = get_tw(a, p, fr, deg, dev)
    info = dict(ply=a.ply, rows_in=N, protected=int(prot.sum()), steps=steps, cfg={k: cfg[k] for k in steps}); src = np.arange(N)
    for st in steps:
        ii = {}; t0 = time.time()
        if st == "floor":
            p, prot, tw, km = floor_step(a, cfg["floor"], p, prot, tw, s, R, t, fr, deg, dev, ii)
        elif st == "bg":
            p, prot, tw, km = bg_step(a, cfg["bg"], p, prot, tw, s, R, t, fr, deg, dev, ii)
        else:
            raise SystemExit(f"unknown step {st}")
        src = np.concatenate([src[km], np.full(len(p["means"]) - int(km.sum()), -1)])   # source row of every output row (-1: new disc)
        if tw is not None and len(tw) < len(src):
            tw = np.concatenate([tw, np.ones(len(src) - len(tw))])          # new discs: never candidates of a later step (protected anyway)
        ii["seconds"] = round(time.time() - t0); info[st] = ii
    arr = np.zeros(len(p["means"]), dtype=vert.data.dtype); old = src >= 0; arr[old] = vert.data[src[old]]
    # protected tail stays last (needle_fix / later steps rely on compose's row order only through counts)
    save_ply(a.out, arr, p); info.update(rows_out=int(len(p["means"])), out=a.out, protected_out=int(prot.sum()))
    json.dump(info, open(os.path.splitext(a.out)[0] + "_clean.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print("SCENE_CLEAN " + json.dumps({k: v for k, v in info.items() if k not in ("cfg",)}, default=str)[:3000], flush=True)


if __name__ == "__main__":
    main()
