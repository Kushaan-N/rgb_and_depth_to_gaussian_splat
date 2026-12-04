#!/usr/bin/env python3
"""Semi-transparent haze shell around the meshed objects (config block object_layers.haze). gsplat venv, GPU.

Zones per gaussian (metric frame): mesh distance = to the nearest final object-mesh vertex (<layers>/obj*_mesh.npz), outside / inside
by that vertex's normal; surface = within surf_m of a mesh; BAND = outside the mesh, surf_m < distance <= band_m, above floor_h
(the floor and the contact strip under an object are never band). Steps (--steps, default: config `steps`):

  diag     close orbit views of --diag-ids (<orbit dataset> views o<id>_h*): blend weight of every gaussian; report the band
           gaussians' opacity / size / training support / mesh and LiDAR distance / "in front of the surface" statistics,
           weighted by how much they draw in those views -> <work>/haze_diag.json + <view>_band.jpg (render | band alpha)
  carve    free-space carving: every training frame's first surface = min(LiDAR ray distance <stem>_depth.npy, mesh ray cast);
           a band gaussian drawn in a frame whose centre lies more than carve_m in FRONT of that surface counts a "front" view.
           Removed: band, opacity < carve_op, front in >= carve_min_views views and >= carve_frac of its drawn views with a valid
           surface, and farther than protect_m from every LiDAR return and mesh vertex (thin real structure stays)
  glitter  the v24 speckle recolour (bg_refine.glitter) on the mesh-SURFACE tier with the stricter surf_glitter_* thresholds
  tune     mask-guided band fine-tune: only band rows train (real-frame L1+SSIM anchor, every step) + ent_lambda x opacity
           entropy (binarise: solid or gone) + mask_lambda x band alpha outside the object's 2-D mask in its neighbourhood
           (mask = SAM 2.1 object masks of detect_objects.py segment that overlap the mesh silhouette, OR the silhouette;
           neighbourhood = silhouette dilated by nbhd_px): the floor / wall behind are not band rows, so they keep rendering
  shadow   contact shadow (ambient occlusion from the mesh): floor-band gaussians (|h| < shadow_band_h, not mesh surface) within
           shadow_reach_m of an object's floor projection (all mesh vertices projected on the floor plane) get colour x (1 - k_obj ao),
           ao = exp(-(d / shadow_sigma_m)^2), d = horizontal distance to that projection (0 under the object); k_obj in [0, shadow_kmax]
           is FITTED per object on the real training frames that see it (no shadow where the photos have none). Where the shadow
           replaces it, the semi-transparent floor-band haze goes first: opacity < shadow_haze_op, > shadow_haze_h above the plane,
           within shadow_haze_m of the projection with ao >= shadow_haze_ao
  haze_clean.py --ply IN --out OUT --dir <layers dir> --dataset TRAIN --sim3-json S --cfg-json cfg --work W --cloud LIDAR
                [--seg-dir <detect>/seg] [--orbit <orbit dataset>] [--steps diag carve glitter tune] [--set k=v]
"""
from __future__ import annotations
import argparse, glob, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
DEF = dict(enable=False, steps=["carve", "glitter", "tune"], surf_m=0.006, band_m=0.15, floor_h=0.03, carve_m=0.02, carve_op=0.8,
           carve_min_views=2, carve_frac=0.5, protect_m=0.01, carve_every=2, surf_glitter_smax_m=0.004, surf_glitter_tw=0.05,
           surf_glitter_dev=0.2, tune_iters=600, tune_lr_mult=0.5, ent_lambda=0.01, mask_lambda=0.1, nbhd_px=25, seg_every=1,
           diag_ids=[2, 6, 19, 21, 3, 25, 26], display_scale=1.8, shadow_band_h=0.05, shadow_sigma_m=0.05, shadow_reach_m=0.15, shadow_kmax=0.6,
           shadow_haze_op=0.5, shadow_haze_h=0.008, shadow_haze_m=0.10, shadow_haze_ao=0.2, shadow_iters=300, shadow_lr=0.05, shadow_views=24,
           smear_lum=0.25, smear_reach_m=0.3, smear_h_m=0.3, base_reach_m=0.3, base_h_m=0.3, base_tw=0.02, base_views=2, base_dev=0.1,
           base_radii=[0.25, 0.5], base_stat="median", base_donor_tw=0.05, base_donor_dh_m=0.05, base_donor_mesh_m=0.05)


def zones(a, cfg, Xm, s, R, t):
    from scipy.spatial import cKDTree
    ej = json.load(open(os.path.join(a.dir, "evidence.json"))); n = np.asarray(ej["floor"]["n"], float); d = float(ej["floor"]["d"])
    Ms = [(int(os.path.basename(f)[3:].split("_")[0]), np.load(f)) for f in sorted(glob.glob(os.path.join(a.dir, "obj*_mesh.npz")))]
    V = np.concatenate([z["V"] for _, z in Ms]).astype(np.float64); Nn = np.concatenate([z["N"] for _, z in Ms]).astype(np.float64)
    oid = np.concatenate([np.full(len(z["V"]), i) for i, z in Ms])
    dm, j = cKDTree(V).query(Xm, distance_upper_bound=1.0); jj = np.minimum(j, len(V) - 1)
    out = ((Xm - V[jj]) * Nn[jj]).sum(1) > 0; h = Xm @ n + d
    band = np.isfinite(dm) & (dm > cfg["surf_m"]) & (dm <= cfg["band_m"]) & out & (h > cfg["floor_h"])
    surf = np.isfinite(dm) & (dm <= cfg["surf_m"])
    return dict(dm=np.where(np.isfinite(dm), dm, 9.0), obj=np.where(np.isfinite(dm), oid[jj], -1), band=band, surf=surf, h=h, inside=np.isfinite(dm) & ~out,
                meshes=Ms, V=V)


def surf_render(Rv, ps, w2c, cam):
    """the mesh-surface rows alone (viewer-exact): (z depth where their alpha >= 0.5 else inf, silhouette) -- the object's first
    surface without a ray tracer (the surface rows are the meshes' surface gaussians + the splat's own seen object surface)."""
    import torch
    from finetune_ply_viewer import cam_args
    _, al, dz = Rv.render(ps, w2c, *cam_args(cam), sh_degree=0, depth=True); sil = al >= 0.5
    return torch.where(sil, dz, torch.full_like(dz, float("inf"))), sil


def lidar_z(path, cam):
    """LiDAR ray-distance map (<stem>_depth.npy, dataset units) -> z depth (inf where invalid)."""
    from finetune_ply_viewer import cam_args
    L = np.load(path).astype(np.float64); fx, fy, cx, cy, W, H = cam_args(cam); xs, ys = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    nr = np.sqrt(((xs - cx) / fx) ** 2 + ((ys - cy) / fy) ** 2 + 1); return np.where(L > 0, L / nr, np.inf)


def front_stats(a, cfg, p, Z, fr, deg, dev, s, R, t):
    """per gaussian: #training frames drawing it (w > 1/255) with a valid first surface, #of those where it is > carve_m in front."""
    import torch
    from clean_haze import make_raster
    from finetune_ply_viewer import cam_args, to_t
    Rr = make_raster(cfg["display_scale"]); N = len(p["means"]); sm = torch.tensor(Z["surf"], device=dev); ps = {k: v[sm] for k, v in p.items()}
    nval = torch.zeros(N, dtype=torch.int32, device=dev); nfr = torch.zeros(N, dtype=torch.int32, device=dev); tol = cfg["carve_m"] / s
    band = torch.tensor(Z["band"], device=dev); t0 = time.time()
    for i, (nm, cam, c2w) in enumerate(fr[::max(1, cfg["carve_every"])]):
        w2c = to_t(np.linalg.inv(c2w), dev); W, H = cam_args(cam)[4:]
        with torch.no_grad():
            S = surf_render(Rr, ps, w2c, cam)[0]
        dp = os.path.join(a.dataset, "images", os.path.splitext(nm)[0] + "_depth.npy")
        if os.path.exists(dp):
            S = torch.minimum(S, torch.tensor(lidar_z(dp, cam), dtype=torch.float32, device=dev))
        with torch.no_grad():
            Rr.render(p, w2c, *cam_args(cam), sh_degree=0); gid, _, w = Rr.pairs
            drawn = torch.zeros(N, dtype=torch.bool, device=dev); drawn[gid[w > 1 / 255]] = True; g = torch.nonzero(drawn & band)[:, 0]
            Pc = p["means"][g] @ w2c[:3, :3].T + w2c[:3, 3]; fx, fy, cx, cy, _, _ = cam_args(cam)
            u = (fx * Pc[:, 0] / Pc[:, 2].clamp_min(1e-6) + cx).long().clamp(0, W - 1); v = (fy * Pc[:, 1] / Pc[:, 2].clamp_min(1e-6) + cy).long().clamp(0, H - 1)
            sd = S[v, u]; ok = torch.isfinite(sd) & (Pc[:, 2] > 0); r = Pc[:, 2]
            nval[g[ok]] += 1; nfr[g[ok & (r < sd - tol)]] += 1
        if i % 50 == 0:
            print(f"[haze] front stats {i} ({time.time() - t0:.0f}s)", flush=True)
    return nval.cpu().numpy(), nfr.cpu().numpy()


def diag(a, cfg, p, Z, st, fs, deg, dev, info):
    import torch
    from PIL import Image
    from clean_haze import make_raster
    from finetune_ply_viewer import frames, cam_args, to_t
    from bg_refine import share_params
    Rr = make_raster(cfg["display_scale"]); N = len(p["means"]); wb = torch.zeros(N, device=dev); band = torch.tensor(Z["band"], device=dev)
    shp = share_params(p, band); views = [v for v in frames(a.orbit, 0, "all") if any(v[0].startswith(f"o{i}_h") for i in cfg["diag_ids"])]
    od = os.path.join(a.work, "diag"); os.makedirs(od, exist_ok=True); pv = []
    for nm, cam, c2w in views:
        with torch.no_grad():
            w2c = to_t(np.linalg.inv(c2w), dev); img, al, _ = Rr.render(p, w2c, *cam_args(cam), sh_degree=deg); gid, _, w = Rr.pairs
            wb.index_add_(0, gid, w); ba = Rr.render(shp, w2c, *cam_args(cam), sh_degree=0)[0][..., 0]
        nb = (ba > 0.02); pv.append(dict(view=nm, band_px=int(nb.sum()), band_alpha_mean=round(float(ba[nb].mean()) if nb.any() else 0.0, 3)))
        hm = np.stack([ba.cpu().numpy()] * 3, -1)
        Image.fromarray((np.concatenate([img.cpu().numpy(), hm], 1) * 255).clip(0, 255).astype(np.uint8)).save(os.path.join(od, nm[:-4] + "_band.jpg"), quality=85)
    wb = wb.cpu().numpy(); op = 1 / (1 + np.exp(-p["opacities"].cpu().numpy())); smax = a._s * np.exp(p["scales"].cpu().numpy()).max(1)
    q = [0.1, 0.25, 0.5, 0.75, 0.9]

    def qs(x, m):
        x, ww = np.asarray(x, np.float64)[m], wb[m]; o = np.argsort(x); c = np.cumsum(ww[o]); c /= max(c[-1], 1e-12)
        return [round(float(x[o][min(np.searchsorted(c, qq), len(x) - 1)]), 4) for qq in q] if m.any() else None
    vis = wb > 1e-3; bm = vis & Z["band"]; ff = np.where(fs[0] > 0, fs[1] / np.maximum(fs[0], 1), np.nan)
    feats = dict(opacity=op, smax_m=smax, train_max_w=st["train_max_w"], nviews=st["nviews"], mesh_m=Z["dm"], lidar_m=a._dlid, h_m=Z["h"],
                 front_views=fs[1], front_frac=np.nan_to_num(ff, nan=-1))
    info.update(views=len(views), per_view=pv, band_rows=int(Z["band"].sum()), band_share_of_orbit_weight=round(float(wb[bm].sum() / max(wb[vis].sum(), 1e-9)), 4),
                band_weighted_quantiles={k: qs(v, bm) for k, v in feats.items()}, quantiles=q,
                band_opacity_bins={f"{lo}-{hi}": round(float(wb[bm & (op >= lo) & (op < hi)].sum() / max(wb[bm].sum(), 1e-9)), 4) for lo, hi in ((0, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 0.9), (0.9, 1.01))},
                band_front_share=round(float(wb[bm & (ff >= cfg["carve_frac"]) & (fs[1] >= cfg["carve_min_views"])].sum() / max(wb[bm].sum(), 1e-9)), 4))
    print("[haze] diag " + json.dumps({k: v for k, v in info.items() if k != "per_view"}), flush=True)


def carve(cfg, p, Z, fs, dlid, info):
    import torch
    op = 1 / (1 + np.exp(-p["opacities"].cpu().numpy())); nval, nfr = fs
    rm = Z["band"] & (op < cfg["carve_op"]) & (nfr >= cfg["carve_min_views"]) & (nfr >= cfg["carve_frac"] * np.maximum(nval, 1)) & \
        (dlid > cfg["protect_m"]) & (Z["dm"] > cfg["protect_m"])
    info.update(band=int(Z["band"].sum()), removed=int(rm.sum()), removed_by_obj={str(k): int(v) for k, v in zip(*np.unique(Z["obj"][rm], return_counts=True))})
    print("[haze] carve " + json.dumps(info), flush=True)
    keep = ~rm; kt = torch.tensor(keep, device=p["means"].device)
    return {k: v[kt] for k, v in p.items()}, keep


def object_masks(a, cfg, Z, p, fr, s, R, t):
    """per training frame with a segmentation: (object mask, neighbourhood) as bool (H, W) -- None when no mesh is in view."""
    import cv2, torch
    from detect_objects import load_seg
    from finetune_ply_viewer import ViewerRaster, to_t
    Rv = ViewerRaster("ss352", "exact", display_scale=cfg["display_scale"]); sm = torch.tensor(Z["surf"], device=p["means"].device)
    ps = {k: v[sm] for k, v in p.items()}; out = {}
    for nm, cam, c2w in fr[::max(1, cfg["seg_every"])]:
        f = os.path.join(a.seg_dir, os.path.splitext(nm)[0] + ".npz") if a.seg_dir else ""
        if not os.path.exists(f):
            continue
        with torch.no_grad():
            sil = surf_render(Rv, ps, to_t(np.linalg.inv(c2w), p["means"].device), cam)[1].cpu().numpy()
        if sil.sum() < 50:
            continue
        M, _, _, _, K = load_seg(f); obj = sil.copy()
        for m, k in zip(M, K):
            if k == "object" and (m & sil).sum() > 0.3 * m.sum():
                obj |= m
        k_ = 2 * cfg["nbhd_px"] + 1; nb = cv2.dilate(sil.astype(np.uint8), np.ones((k_, k_), np.uint8)).astype(bool)
        out[nm] = (obj, nb & ~cv2.dilate(obj.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool))
    return out


def tune(a, cfg, p, Z, fr, deg, dev, s, R, t, info):
    import torch
    from finetune_ply_viewer import ViewerRaster, cam_args, to_t
    from refine_poses_gsplat import load_rgb, psnr, ssim
    from bg_refine import share_params
    masks = object_masks(a, cfg, Z, p, fr, s, R, t); band = torch.tensor(Z["band"], device=dev)
    rgb = {n_: load_rgb(os.path.join(a.dataset, "images", n_), dev) for n_, _, _ in fr}
    mk = {k: (torch.tensor(v[1], device=dev)) for k, v in masks.items()}
    params = torch.nn.ParameterDict({k: torch.nn.Parameter(v.clone()) for k, v in p.items()})
    centres = np.stack([c[:3, 3] for _, _, c in fr]); sc_ = float(np.linalg.norm(centres - centres.mean(0), axis=1).max()) * 1.1
    lr = {"means": 1.6e-6 * sc_, "scales": 5e-3, "quats": 1e-3, "opacities": 0.025, "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
    opt = torch.optim.Adam([{"params": [params[k]], "lr": lr[k] * cfg["tune_lr_mult"], "name": k} for k in params], eps=1e-15)
    Rv = ViewerRaster("ss352", "exact", display_scale=cfg["display_scale"]); rng = np.random.default_rng(0); t0 = time.time(); hist = []
    trs = fr[::max(1, len(fr) // 30)]

    def evp():
        with torch.no_grad():
            return round(float(np.mean([psnr(Rv.render({k: v.detach() for k, v in params.items()}, to_t(np.linalg.inv(c2w), dev), *cam_args(cam), sh_degree=deg)[0],
                                             rgb[n_].float() / 255) for n_, cam, c2w in trs])), 3)
    p0 = evp(); seg = [x for x in fr if x[0] in mk]
    for it in range(cfg["tune_iters"]):
        use_m = bool(seg) and it % 2 == 1; nm, cam, c2w = seg[rng.integers(len(seg))] if use_m else fr[rng.integers(len(fr))]
        w2c = to_t(np.linalg.inv(c2w), dev); img = Rv.render(params, w2c, *cam_args(cam), sh_degree=deg)[0]; gt = rgb[nm].float() / 255
        loss = 0.8 * (img - gt).abs().mean() + 0.2 * (1 - ssim(img.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None]))
        o = torch.sigmoid(params["opacities"][band]).clamp(1e-4, 1 - 1e-4); ent = -(o * o.log() + (1 - o) * (1 - o).log()).mean()
        loss = loss + cfg["ent_lambda"] * ent; lm = torch.zeros((), device=dev)
        if use_m and mk[nm].any():
            ba = Rv.render(share_params(params, band), w2c, *cam_args(cam), sh_degree=0)[0][..., 0]; lm = ba[mk[nm]].mean(); loss = loss + cfg["mask_lambda"] * lm
        opt.zero_grad(set_to_none=True); loss.backward()
        for prm in params.values():
            if prm.grad is not None:
                prm.grad[~band] = 0; prm.grad[~torch.isfinite(prm.grad)] = 0
        opt.step()
        if it % 100 == 0:
            hist.append(dict(it=it, loss=round(float(loss), 4), ent=round(float(ent), 4), mask=round(float(lm), 4))); print(f"[haze] tune {hist[-1]} ({time.time() - t0:.0f}s)", flush=True)
    info.update(seg_frames=len(seg), train_psnr_before=p0, train_psnr_after=evp(), hist=hist,
                band_opacity_after_bins={f"{lo}-{hi}": int(((torch.sigmoid(params["opacities"][band]) >= lo) & (torch.sigmoid(params["opacities"][band]) < hi)).sum()) for lo, hi in ((0, 0.1), (0.1, 0.5), (0.5, 0.9), (0.9, 1.01))})
    print("[haze] tune " + json.dumps({k: v for k, v in info.items() if k != "hist"}), flush=True)
    return {k: v.detach() for k, v in params.items()}


def shadow(a, cfg, p, Z, fr, deg, dev, s, R, t, info):
    import torch
    from scipy.spatial import cKDTree
    from finetune_ply_viewer import ViewerRaster, cam_args, to_t
    from refine_poses_gsplat import load_rgb, psnr
    C0_ = 0.28209479177387814
    ej = json.load(open(os.path.join(a.dir, "evidence.json"))); n = np.asarray(ej["floor"]["n"], float); d = float(ej["floor"]["d"])
    e1 = np.cross(n, [1.0, 0, 0]); e1 = e1 if np.linalg.norm(e1) > 0.3 else np.cross(n, [0, 1.0, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)
    Xm = s * p["means"].cpu().numpy().astype(np.float64) @ R.T + t; h = Xm @ n + d; uv = np.stack([Xm @ e1, Xm @ e2], 1)
    fb = (np.abs(h) < cfg["shadow_band_h"]) & ~Z["surf"]; ids = [i for i, _ in Z["meshes"]]
    ao = np.zeros(len(Xm)); oi = np.full(len(Xm), -1); dmin = np.full(len(Xm), np.inf)
    for k, (oid, z) in enumerate(Z["meshes"]):
        V = z["V"].astype(np.float64); fp = np.stack([V @ e1, V @ e2], 1)[::4]; tr = cKDTree(fp)
        dd = tr.query(uv[fb], distance_upper_bound=cfg["shadow_reach_m"])[0]; a_ = np.where(np.isfinite(dd), np.exp(-(dd / cfg["shadow_sigma_m"]) ** 2), 0)
        ii = np.nonzero(fb)[0]; better = a_ > ao[ii]; ao[ii[better]] = a_[better]; oi[ii[better]] = k; dmin[ii[better]] = dd[better]
    op = 1 / (1 + np.exp(-p["opacities"].cpu().numpy()))
    rm = fb & (op < cfg["shadow_haze_op"]) & (h > cfg["shadow_haze_h"]) & (dmin <= cfg["shadow_haze_m"]) & (ao >= cfg["shadow_haze_ao"])
    keep = ~rm; kt = torch.tensor(keep, device=dev); p = {k: v[kt] for k, v in p.items()}; ao, oi = ao[keep], oi[keep]
    sel = np.nonzero(oi >= 0)[0]; st = torch.tensor(sel, device=dev); aot = torch.tensor(ao[sel], dtype=torch.float32, device=dev); oit = torch.tensor(oi[sel], device=dev)
    rgb0 = (0.5 + C0_ * p["sh0"][st, 0]).detach(); shN0 = p["shN"][st].detach()
    logit = torch.nn.Parameter(torch.full((len(ids),), -2.0, device=dev)); opt = torch.optim.Adam([logit], lr=cfg["shadow_lr"])
    def apply(pp):
        f = 1 - torch.sigmoid(logit)[oit] * cfg["shadow_kmax"] * aot
        q = dict(pp); sh0 = pp["sh0"].clone(); sh0[st, 0] = (rgb0 * f[:, None] - 0.5) / C0_; q["sh0"] = sh0
        if pp["shN"].shape[1]:
            shN = pp["shN"].clone(); shN[st] = shN0 * f[:, None, None]; q["shN"] = shN
        return q
    vs = set()
    for oid in ids:
        f_ = os.path.join(a.dir, "ev", f"obj{oid}.npz")
        if os.path.exists(f_):
            v_ = [str(x) for x in np.load(f_)["views"]]; vs.update(v_[::max(1, len(v_) // cfg["shadow_views"])])
    frs = [x for x in fr if x[0] in vs]; Rv = ViewerRaster("ss352", "exact", display_scale=cfg["display_scale"]); rng = np.random.default_rng(0)
    rgb = {n_: load_rgb(os.path.join(a.dataset, "images", n_), dev) for n_, _, _ in frs}; pd = {k: v.detach() for k, v in p.items()}
    def evp(pp):
        with torch.no_grad():
            return round(float(np.mean([psnr(Rv.render(pp, to_t(np.linalg.inv(c2w), dev), *cam_args(cam), sh_degree=deg)[0], rgb[n_].float() / 255) for n_, cam, c2w in frs[::4]])), 3)
    p0 = evp(pd)
    for it in range(cfg["shadow_iters"]):
        nm, cam, c2w = frs[rng.integers(len(frs))]; img = Rv.render(apply(pd), to_t(np.linalg.inv(c2w), dev), *cam_args(cam), sh_degree=deg)[0]
        loss = (img - rgb[nm].float() / 255).abs().mean(); opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    with torch.no_grad():
        p = apply(pd); kk = (torch.sigmoid(logit) * cfg["shadow_kmax"]).cpu().numpy()
    info.update(floor_band_rows=int(fb.sum()), haze_removed=int(rm.sum()), shaded_rows=int(len(sel)), frames=len(frs), psnr_before=p0, psnr_after=evp(p),
                k={str(i): round(float(x), 3) for i, x in zip(ids, kk)})
    print("[haze] shadow " + json.dumps(info), flush=True)
    return {k: v.detach() for k, v in p.items()}, keep


def smear_diag(a, cfg, p, Z, st, deg, dev, info):
    """dark smear at an object's base (v25: o2): in the close orbit views of --diag-ids, pixels that are dark (luminance <
    smear_lum), outside the object's surface silhouette (its mesh-surface rows rendered alone, alpha < 0.5) and within the
    object's floor neighbourhood (the blend-weighted point is < smear_reach_m from the object's floor projection, < smear_h_m
    high) are traced to the gaussians drawing them. Per gaussian: tier, inserted (compose row: on a mesh vertex, < 0.2 mm), inside
    the mesh, colour, opacity, size, training support, mesh / LiDAR distance, height."""
    import torch
    from PIL import Image
    from scipy.spatial import cKDTree
    from clean_haze import make_raster
    from finetune_ply_viewer import frames, cam_args, to_t
    s = a._s; s_, R, t = a._sim3; N = len(p["means"]); Rr = make_raster(cfg["display_scale"])
    ej = json.load(open(os.path.join(a.dir, "evidence.json"))); n = np.asarray(ej["floor"]["n"], float); d = float(ej["floor"]["d"])
    e1 = np.cross(n, [1.0, 0, 0]); e1 = e1 if np.linalg.norm(e1) > 0.3 else np.cross(n, [0, 1.0, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)
    Xm = s * p["means"].cpu().numpy().astype(np.float64) @ R.T + t; uv = np.stack([Xm @ e1, Xm @ e2], 1)
    op = 1 / (1 + np.exp(-p["opacities"].cpu().numpy())); rgb = np.clip(0.5 + 0.28209479177387814 * p["sh0"][:, 0].cpu().numpy(), 0, 1); lum = rgb.mean(1)
    smax = s * np.exp(p["scales"].cpu().numpy()).max(1); flat = np.sort(np.exp(p["scales"].cpu().numpy()), 1); flat = flat[:, 0] / np.maximum(flat[:, 1], 1e-12)
    inserted = Z["dm"] < 2e-4; inside = Z["inside"]
    out = {}
    for oid in cfg["diag_ids"]:
        z = dict(Z["meshes"])[oid]; V = z["V"].astype(np.float64); fp = cKDTree(np.stack([V @ e1, V @ e2], 1)[::4])
        near = (fp.query(uv, distance_upper_bound=cfg["smear_reach_m"])[0] < np.inf) & (Z["h"] < cfg["smear_h_m"])
        surf_o = torch.tensor(Z["surf"] & (Z["obj"] == oid), device=dev); ps = {k: v[surf_o] for k, v in p.items()}
        nt = torch.tensor(near, device=dev); wsm = torch.zeros(N, device=dev); wall = torch.zeros(N, device=dev); od = os.path.join(a.work, f"smear_o{oid}"); os.makedirs(od, exist_ok=True)
        views = [v for v in frames(a.orbit, 0, "all") if v[0].startswith(f"o{oid}_h")]; npx = []
        for nm, cam, c2w in views:
            with torch.no_grad():
                w2c = to_t(np.linalg.inv(c2w), dev); _, als, _ = Rr.render(ps, w2c, *cam_args(cam), sh_degree=0)
                img, al, _ = Rr.render(p, w2c, *cam_args(cam), sh_degree=deg); gid, pid, w = Rr.pairs
                nearpx = torch.zeros(img.shape[0] * img.shape[1], device=dev).index_add_(0, pid, w * nt[gid].float()).view(img.shape[:2])
                m = (img.mean(-1) < cfg["smear_lum"]) & (als < 0.5) & (nearpx > 0.5 * al) & (al > 0.5)
                mf = m.reshape(-1).float(); wsm.index_add_(0, gid, w * mf[pid]); wall.index_add_(0, gid, w * nt[gid].float())
            npx.append(int(m.sum()))
            Image.fromarray(np.concatenate([(img.cpu().numpy() * 255).astype(np.uint8), np.repeat((m.cpu().numpy()[..., None] * 255).astype(np.uint8), 3, -1)], 1)).save(os.path.join(od, nm[:-4] + ".jpg"), quality=85)
        wsm, wall = wsm.cpu().numpy(), wall.cpu().numpy(); sm = wsm > 1e-4; tot = max(wsm.sum(), 1e-9)
        def qs(x, m_, ww):
            x, ww = np.asarray(x, np.float64)[m_], ww[m_]; o = np.argsort(x); c = np.cumsum(ww[o]); c /= max(c[-1], 1e-12)
            return [round(float(x[o][min(np.searchsorted(c, q), len(x) - 1)]), 4) for q in (0.1, 0.25, 0.5, 0.75, 0.9)] if m_.any() else None
        tier = np.where(inserted, "inserted_mesh", np.where(Z["surf"], "splat_on_mesh_surface", np.where(Z["band"], "band", np.where(np.abs(Z["h"]) < 0.03, "floor_band", "other"))))
        feats = dict(opacity=op, lum=lum, smax_m=smax, flat=flat, train_max_w=st["train_max_w"], nviews=st["nviews"], mesh_m=Z["dm"], lidar_m=a._dlid, h_m=Z["h"])
        out[str(oid)] = dict(views=len(views), smear_px=int(sum(npx)),
                             tier_share={tt: round(float(wsm[tier == tt].sum() / tot), 4) for tt in np.unique(tier)},
                             inside_share=round(float(wsm[inside].sum() / tot), 4), own_object_share=round(float(wsm[Z["obj"] == oid].sum() / tot), 4),
                             smear_weighted={k: qs(v, sm, wsm) for k, v in feats.items()}, near_weighted={k: qs(v, wall > 1e-4, wall) for k, v in feats.items()})
        print(f"[haze] smear o{oid} " + json.dumps(out[str(oid)]), flush=True)
    info.update(out)


def base_fix(cfg, p, Z, st, s, R, t, a, info):
    """dark smear at object bases (smear_diag on v25 o2: 53 % floor band + 45 % band / low clutter, NOT the inserted mesh rows; dark
    (luminance median 0.10), opaque, 1-8 cm, drawn by ~no training view (median 1 view, weight 0.005): the occluded floor / clutter
    under and between the object's parts that no camera saw, keeping the object's dark colour). Gaussians within base_reach_m of
    an object's floor projection, below base_h_m, not on a mesh surface, drawn by <= base_views training views or with training
    weight < base_tw, whose colour deviates by > base_dev from their reliable neighbours (training weight >= base_donor_tw, opacity
    > 0.3, farther than base_donor_mesh_m from every mesh, within base_donor_dh_m in height, nearest radius of base_radii with any donor) take the donors' opacity x area weighted
    colour, view-dependent part dropped. Seen surfaces (tape, LiDAR-confirmed floor that cameras saw) are never candidates."""
    import torch
    from scipy.spatial import cKDTree
    C0_ = 0.28209479177387814; dev = p["means"].device
    ej = json.load(open(os.path.join(a.dir, "evidence.json"))); n = np.asarray(ej["floor"]["n"], float); d = float(ej["floor"]["d"])
    e1 = np.cross(n, [1.0, 0, 0]); e1 = e1 if np.linalg.norm(e1) > 0.3 else np.cross(n, [0, 1.0, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)
    Xm = s * p["means"].cpu().numpy().astype(np.float64) @ R.T + t; uv = np.stack([Xm @ e1, Xm @ e2], 1); h = Xm @ n + d
    near = np.zeros(len(Xm), bool)
    for _, z in Z["meshes"]:
        V = z["V"].astype(np.float64); near |= cKDTree(np.stack([V @ e1, V @ e2], 1)[::4]).query(uv, distance_upper_bound=cfg["base_reach_m"])[0] < np.inf
    op = 1 / (1 + np.exp(-p["opacities"].cpu().numpy())); rgb = np.clip(0.5 + C0_ * p["sh0"][:, 0].cpu().numpy(), 0, 1)
    area = (s * np.exp(p["scales"].cpu().numpy())) ** 2; area = np.sort(area, 1)[:, 1:].prod(1) ** 0.5
    weak = (st["nviews"] <= cfg["base_views"]) | (st["train_max_w"] < cfg["base_tw"])
    cand = near & (h < cfg["base_h_m"]) & ~Z["surf"] & weak
    # donors: seen, opaque, and not part of / next to an object (its own dark pieces would just copy the smear)
    donor = ~cand & ~Z["surf"] & (op > 0.3) & (st["train_max_w"] >= cfg["base_donor_tw"]) & (Z["dm"] > cfg["base_donor_mesh_m"]); di = np.nonzero(donor)[0]; tr = cKDTree(Xm[di])
    ci = np.nonzero(cand)[0]; nb = np.zeros((len(ci), 3)); has = np.zeros(len(ci), bool)
    for r in cfg["base_radii"]:
        todo = np.nonzero(~has)[0]
        if not len(todo):
            break
        lst = tr.query_ball_point(Xm[ci[todo]], r)
        for k, js in zip(todo, lst):
            if not js:
                continue
            js = di[np.asarray(js)]; js = js[np.abs(h[js] - h[ci[k]]) <= cfg["base_donor_dh_m"]]
            if len(js):
                if cfg["base_stat"] == "median":                            # robust: the seen floor dominates, a dark seen strip next to
                    nb[k] = np.median(rgb[js], 0)                           # the object (its shadowed interior) does not
                else:
                    w = op[js] * area[js]; nb[k] = (w[:, None] * rgb[js]).sum(0) / max(w.sum(), 1e-12)
                has[k] = True
    fix = has & (np.abs(rgb[ci] - nb).max(1) > cfg["base_dev"]); fi = ci[fix]
    sh0 = p["sh0"].clone(); sh0[torch.tensor(fi, device=dev), 0] = torch.tensor((nb[fix] - 0.5) / C0_, device=dev, dtype=sh0.dtype); p["sh0"] = sh0
    if p["shN"].shape[1] and len(fi):
        shN = p["shN"].clone(); shN[torch.tensor(fi, device=dev)] = 0; p["shN"] = shN
    lum = rgb.mean(1)
    info.update(candidates=int(cand.sum()), recoloured=int(fix.sum()), no_donor=int((~has).sum()), darker_fixed=int((lum[fi] < nb[fix].mean(1)).sum()),
                recoloured_by_obj={str(k): int(v) for k, v in zip(*np.unique(Z["obj"][fi], return_counts=True))})
    print("[haze] base_fix " + json.dumps(info), flush=True)
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("--ply", "--dir", "--dataset", "--sim3-json", "--work"):
        ap.add_argument(k, required=True)
    ap.add_argument("--out", default=None); ap.add_argument("--cfg-json", default=None); ap.add_argument("--cloud", default=None)
    ap.add_argument("--seg-dir", default=None); ap.add_argument("--orbit", default=None); ap.add_argument("--steps", nargs="*", default=None)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args(); os.makedirs(a.work, exist_ok=True)
    import torch
    from finetune_ply_viewer import load_ply, save_ply, sh_deg, frames
    from bg_refine import sim3, view_stats, lidar_dist, glitter, NEAR_DEF
    cj = json.load(open(a.cfg_json)) if a.cfg_json and os.path.exists(a.cfg_json) else {}
    cfg = dict(DEF, **(cj.get("haze") or {}))
    for kv in a.set:
        k, v = kv.split("=", 1)
        try:
            cfg[k] = json.loads(v)
        except json.JSONDecodeError:
            cfg[k] = v
    steps = a.steps if a.steps is not None else cfg["steps"]
    dev = "cuda"; s, R, t = sim3(a.sim3_json); a._s = s; vert, p = load_ply(a.ply, dev); N = len(p["means"]); deg = sh_deg(p); fr = frames(a.dataset, 0, "all")
    Xm = s * p["means"].cpu().numpy().astype(np.float64) @ R.T + t; Z = zones(a, cfg, Xm, s, R, t); a._dlid = dlid = lidar_dist(a, Xm)
    info = dict(ply=a.ply, rows_in=N, band=int(Z["band"].sum()), surface=int(Z["surf"].sum()), steps=steps, cfg=cfg); src = np.arange(N)
    print(f"[haze] {N} rows: band {int(Z['band'].sum())}, mesh surface {int(Z['surf'].sum())}", flush=True)
    sub = lambda d_, k_: {kk: (v[k_] if isinstance(v, np.ndarray) and len(v) == len(k_) else v) for kk, v in d_.items()}
    a._sim3 = (s, R, t)
    st = view_stats(p, fr, deg, dev, 1) if any(x in steps for x in ("diag", "glitter", "smear_diag")) else None
    fs = front_stats(a, cfg, p, Z, fr, deg, dev, s, R, t) if any(x in steps for x in ("diag", "carve")) else None
    if "diag" in steps:
        ii = {}; diag(a, cfg, p, Z, st, fs, deg, dev, ii); info["diag"] = ii
    if "smear_diag" in steps:
        ii = {}; smear_diag(a, cfg, p, Z, st, deg, dev, ii); info["smear_diag"] = ii
    if "base_fix" in steps:
        st = st if st is not None else view_stats(p, fr, deg, dev, 1)
        ii = {}; p = base_fix(cfg, p, Z, st, s, R, t, a, ii); info["base_fix"] = ii
    if "carve" in steps:
        ii = {}; p, keep = carve(cfg, p, Z, fs, dlid, ii); Z = sub(Z, keep); dlid = dlid[keep]; Xm = Xm[keep]; src = src[keep]
        st = sub(st, keep) if st is not None else None; info["carve"] = ii
    if "glitter" in steps:
        st = st if st is not None else view_stats(p, fr, deg, dev, 1)
        gc = dict(near=dict(NEAR_DEF, glitter_smax_m=cfg["surf_glitter_smax_m"], glitter_tw=cfg["surf_glitter_tw"], glitter_dev=cfg["surf_glitter_dev"]))
        ii = {}; p, keep = glitter(gc, p, Z["surf"], st, Xm, dlid, s, ii); Z = sub(Z, keep); src = src[keep]; info["glitter"] = ii
    if "shadow" in steps:
        ii = {}; p, keep = shadow(a, cfg, p, Z, fr, deg, dev, s, R, t, ii); Z = sub(Z, keep); src = src[keep]; info["shadow"] = ii
    if "tune" in steps:
        ii = {}; p = tune(a, cfg, p, Z, fr, deg, dev, s, R, t, ii); info["tune"] = ii
    if a.out:
        save_ply(a.out, vert.data[src], p); info.update(rows_out=int(len(p["means"])), out=a.out)
    json.dump(info, open(os.path.join(a.work, "haze.json") if not a.out else os.path.splitext(a.out)[0] + "_haze.json", "w"), indent=1,
              default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print("HAZE_CLEAN " + json.dumps({k: v for k, v in info.items() if k not in ("cfg",)}, default=str)[:3000], flush=True)


if __name__ == "__main__":
    main()
