#!/usr/bin/env python3
"""Which gaussians make the colourful speckle ("glitter") seen from novel views? gsplat venv, GPU. Diagnostic only.

Renders --ply (viewer-exact, ss352) at the cameras of every --views dataset (elevated / orbit / background-facing views: no
ground truth needed), marks speckle pixels -- chroma (max - min channel) above --chroma AND far from the local median colour
(|pixel - median_k(pixel)| > --hf): isolated saturated dots in an otherwise smooth, greyish neighbourhood -- and attributes
every speckle pixel to the gaussians that blend into it (blend weights of the exact rasteriser). Gaussians are then described
by what a cleanup rule can use: opacity, needle ratio, flatness, metric size, SH swing (bands >= 1) and its share of the
colour, training-view support (max blend weight, #views, max |cos(normal, view)|), distance to the nearest LiDAR return,
zone (near the path / object margin / mesh surface / background / floor band).

  speckle_diag.py --ply P --views DS1 DS2 ... --dir <layers dir> --dataset TRAIN --sim3-json S --cloud LIDAR --out OUTDIR
-> OUTDIR/diag.json (per-feature quantiles: speckle-weighted vs all visible, per zone), OUTDIR/<view>_speckle.jpg (render | mask)
"""
from __future__ import annotations
import argparse, glob, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ply", required=True); ap.add_argument("--views", nargs="+", required=True); ap.add_argument("--dir", required=True)
    ap.add_argument("--dataset", required=True); ap.add_argument("--sim3-json", required=True); ap.add_argument("--cloud", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--chroma", type=float, default=0.18); ap.add_argument("--hf", type=float, default=0.12)
    ap.add_argument("--near-m", type=float, default=1.0); ap.add_argument("--stats-every", type=int, default=2)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    import torch, torch.nn.functional as F
    from PIL import Image
    from plyfile import PlyData
    from scipy.spatial import cKDTree
    from clean_haze import make_raster
    from finetune_ply_viewer import load_ply, sh_deg, frames, cam_args, to_t
    from scene_clean import feats
    from bg_refine import sim3, bg_mask, view_stats, DEF
    dev = "cuda"; s, R, t = sim3(a.sim3_json); vert, p = load_ply(a.ply, dev); N = len(p["means"]); deg = sh_deg(p)
    fr = frames(a.dataset, 0, "all"); Xm = s * p["means"].cpu().numpy().astype(np.float64) @ R.T + t
    bg, geo = bg_mask(a, dict(DEF, near_m=a.near_m), p["means"].cpu().numpy().astype(np.float64), fr, s, R, t)
    n, d = geo["n"], geo["d"]; h = Xm @ n + d
    Cm = geo["Cm"]; e1, e2 = geo["e1"], geo["e2"]
    dist = cKDTree(np.stack([Cm @ e1, Cm @ e2], 1)).query(np.stack([Xm @ e1, Xm @ e2], 1))[0]
    meshV = [np.load(f)["V"] for f in sorted(glob.glob(os.path.join(a.dir, "obj*_mesh.npz")))]
    dmesh = cKDTree(np.concatenate(meshV)).query(Xm)[0] if meshV else np.full(N, 9.0)
    c = PlyData.read(a.cloud)["vertex"].data; L = np.stack([c["x"], c["y"], c["z"]], 1).astype(np.float64)
    L = L[np.unique(np.floor(L / 0.01).astype(np.int64), axis=0, return_index=True)[1]]; dlid = cKDTree(L).query(Xm)[0]
    zone = np.full(N, "background", dtype=object)
    zone[~bg & (dist <= a.near_m)] = "near_path"; zone[~bg & (dist > a.near_m)] = "object_margin"
    zone[h <= 0.06] = "floor_band"; zone[dmesh < 0.006] = "mesh_surface"
    f = feats(p, s); st = view_stats(p, fr, deg, dev, a.stats_every)
    shn = p["shN"]; dc = p["sh0"][:, 0]; vdshare = (shn.norm(dim=(1, 2)) / (dc.norm(dim=1) + shn.norm(dim=(1, 2)) + 1e-6)).cpu().numpy()
    feat = dict(opacity=f["op"], aniso=f["aniso"], flat=f["flat"], smax_m=f["smax"], sh_swing=f["vd"], sh_share=vdshare,
                train_max_w=st["train_max_w"], nviews=st["nviews"].astype(float), cos_max=st["cos_max"], lidar_m=dlid, path_m=dist, h_m=h)
    Rr = make_raster(1.8); wsp = torch.zeros(N, device=dev); wall = torch.zeros(N, device=dev); per_view = []
    for ds in a.views:
        for nm, cam, c2w in frames(ds, 0, "all"):
            with torch.no_grad():
                img, al, _ = Rr.render(p, to_t(np.linalg.inv(c2w), dev), *cam_args(cam), sh_degree=deg); gid, pid, w = Rr.pairs
                x = img.permute(2, 0, 1)[None]; k = 7
                med = x.unfold(2, k, 1).unfold(3, k, 1).reshape(1, 3, x.shape[2] - k + 1, x.shape[3] - k + 1, -1).median(-1).values
                med = F.pad(med, (k // 2,) * 4, mode="replicate")[0].permute(1, 2, 0)
                chroma = img.max(-1).values - img.min(-1).values; hf = (img - med).abs().max(-1).values
                m = (chroma > a.chroma) & (hf > a.hf) & (al > 0.5)
                mf = m.reshape(-1).float(); wsp.index_add_(0, gid, w * mf[pid]); wall.index_add_(0, gid, w)
            per_view.append(dict(view=f"{os.path.basename(ds.rstrip('/'))}/{nm}", speckle_px=int(m.sum())))
            tag = f"{os.path.basename(ds.rstrip('/'))}_{nm[:-4]}"
            Image.fromarray(np.concatenate([(img.cpu().numpy() * 255).astype(np.uint8), np.repeat((m.cpu().numpy()[..., None] * 255).astype(np.uint8), 3, -1)], 1)).save(
                os.path.join(a.out, tag + "_speckle.jpg"), quality=85)
    wsp, wall = wsp.cpu().numpy(), wall.cpu().numpy(); vis = wall > 1e-3; sp = wsp > 1e-3
    q = [0.1, 0.25, 0.5, 0.75, 0.9]

    def qs(x, wt):
        o = np.argsort(x); cw = np.cumsum(wt[o]); cw /= cw[-1]
        return [round(float(x[o][np.searchsorted(cw, qq)]), 4) for qq in q]
    out = dict(ply=a.ply, views=per_view, speckle_px_total=int(sum(v["speckle_px"] for v in per_view)), quantiles=q,
               zone_share_of_speckle_weight={z: round(float(wsp[zone == z].sum() / max(wsp.sum(), 1e-9)), 4) for z in np.unique(zone)},
               zone_share_of_visible_weight={z: round(float(wall[zone == z].sum() / max(wall.sum(), 1e-9)), 4) for z in np.unique(zone)},
               features={})
    for k_, x in feat.items():
        x = np.asarray(x, np.float64)
        out["features"][k_] = dict(speckle_weighted=qs(x[sp], wsp[sp]), visible_weighted=qs(x[vis], wall[vis]))
    # speckle ratio (speckle weight / visible weight) per gaussian: which simple rules isolate the speckle makers?
    ratio = np.where(vis, wsp / np.maximum(wall, 1e-9), 0); top = vis & (ratio > 0.5) & (wall > 0.05)
    out["top_speckle_gaussians"] = int(top.sum())
    rules = dict(lowop=feat["opacity"] < 0.15, swing=feat["sh_swing"] > 0.4, shshare=feat["sh_share"] > 0.6, needle=feat["aniso"] > 4,
                 fewviews=feat["nviews"] < 3, lowtw=feat["train_max_w"] < 0.1, grazing=(feat["flat"] < 0.5) & (feat["cos_max"] < 0.26),
                 farlidar=feat["lidar_m"] > 0.03, small=feat["smax_m"] < 0.005)
    out["rules"] = {r: dict(share_of_speckle_weight=round(float(wsp[m_].sum() / max(wsp.sum(), 1e-9)), 4),
                            share_of_visible_weight=round(float(wall[m_].sum() / max(wall.sum(), 1e-9)), 4),
                            share_of_top=round(float((top & m_).sum() / max(top.sum(), 1)), 4)) for r, m_ in rules.items()}
    for z in ("near_path", "object_margin", "mesh_surface", "background", "floor_band"):
        zz = top & (zone == z)
        out.setdefault("top_by_zone", {})[z] = dict(n=int(zz.sum()), **{k_: [round(float(np.median(np.asarray(v)[zz])), 4)] if zz.any() else None for k_, v in feat.items()})
    json.dump(out, open(os.path.join(a.out, "diag.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(a.out, "per_gaussian.npz"), wsp=wsp, wall=wall)
    print("SPECKLE_DIAG " + json.dumps({k_: out[k_] for k_ in ("speckle_px_total", "zone_share_of_speckle_weight", "zone_share_of_visible_weight", "rules", "top_speckle_gaussians")}), flush=True)


if __name__ == "__main__":
    main()
