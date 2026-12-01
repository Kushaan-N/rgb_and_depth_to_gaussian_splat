"""Needle / pin smoothing after compose (object_layers.needles config block). CPU only (numpy + plyfile).

A 1-D elongated gaussian (s_max / s_mid > ratio, or long axis s_max > long_cap_m) fits the robot's training views but reads as
a pin / needle from any other angle. Per selected gaussian, mode:
  clamp   long and middle axes set to sqrt(a b T) and sqrt(a b / T) (T = target <= the SOLID_EVAL spike threshold 4): the ratio
          becomes T, the footprint a*b in the plane of the two largest axes is kept, the colour / opacity / SH stay
  split   k = min(split_max, ceil(a / (T b))) gaussians along the long axis, each with long axis a / k, centres spread over the
          +-sqrt(3) a segment (same second moment as the original); pieces still above T are clamped as above
Regions (any of): objects = every evidence object box + object_pad_m (incl. the halo), floor = within floor_h of the LiDAR
floor plane, all = everywhere. Rows inserted by compose (mesh / floor discs) are flat discs (s_max ~ s_mid): never selected.

  needle_fix.py --ply in.ply --out out.ply --dir <layers dir> --sim3-json sim3.json --cfg-json <dir>/config.json [--mode clamp]
Writes <out>_needles.json: per region counts and the spike fraction (opacity > 0.1, s_max / s_mid > 4, SOLID_EVAL's definition)
before / after.
"""
from __future__ import annotations
import argparse, glob, json, os, sys
import numpy as np

DEF = dict(enable=False, mode="split", ratio=4.0, target=2.5, long_cap_m=0.0, regions=["objects", "floor"], object_pad_m=0.25, floor_h=0.06, split_max=4,
           min_opacity=0.02)


def quat_to_mat(q):                                                         # q = (w, x, y, z), rows normalised
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12); w, x, y, z = q.T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], 1)


def regions_of(v, a, cfg, s, R, t):
    Xm = s * (np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64) @ R.T) + t; out = {}
    ef = os.path.join(a.dir, "evidence.json"); ej = json.load(open(ef)); n = np.asarray(ej["floor"]["n"], float); d = float(ej["floor"]["d"])
    h = Xm @ n + d; out["floor"] = (h > -0.10) & (h < cfg["floor_h"])
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from object_layers import Frame
    ob = np.zeros(len(v), bool); pad = cfg["object_pad_m"]
    for f in sorted(glob.glob(os.path.join(a.dir, "ev", "obj*.npz"))):
        z = np.load(f); fr = Frame(z["fr_c0"], z["fr_a1"], z["fr_a2"], z["fr_n"], float(z["fr_d"])); half = np.asarray(z["half"], float); hm = float(z["hmax"])
        Lg = fr.loc(Xm); ob |= (np.abs(Lg[:, 0]) < half[0] + pad) & (np.abs(Lg[:, 1]) < half[1] + pad) & (Lg[:, 2] > -0.05) & (Lg[:, 2] < hm + pad)
    out["objects"] = ob; out["all"] = np.ones(len(v), bool)
    return out


def spike_stats(v, s, masks):
    sc = np.sort(s * np.exp(np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], 1).astype(np.float64)), 1); op = 1 / (1 + np.exp(-np.asarray(v["opacity"], np.float64)))
    sp = (op > 0.1) & (sc[:, 2] / np.maximum(sc[:, 1], 1e-12) > 4)
    return {k: dict(n=int(m.sum()), spike_frac=round(float(sp[m & (op > 0.1)].mean()) if (m & (op > 0.1)).any() else 0.0, 4)) for k, m in masks.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ply", required=True); ap.add_argument("--out", required=True); ap.add_argument("--dir", required=True)
    ap.add_argument("--sim3-json", required=True); ap.add_argument("--cfg-json", default=None); ap.add_argument("--mode", default=None)
    ap.add_argument("--regions", nargs="*", default=None); ap.add_argument("--ratio", type=float, default=None); ap.add_argument("--target", type=float, default=None)
    a = ap.parse_args()
    from plyfile import PlyData, PlyElement
    cfg = dict(DEF)
    if a.cfg_json and os.path.exists(a.cfg_json):
        cfg.update((json.load(open(a.cfg_json)).get("needles") or {}))
    for k in ("mode", "regions", "ratio", "target"):
        if getattr(a, k) is not None:
            cfg[k] = getattr(a, k)
    j = json.load(open(a.sim3_json)); s, R, t = float(j["scale"]), np.array(j["R"]), np.array(j["t"])
    v = PlyData.read(a.ply)["vertex"].data; N = len(v)
    masks = regions_of(v, a, cfg, s, R, t); sel_reg = np.zeros(N, bool)
    for r_ in cfg["regions"]:
        sel_reg |= masks[r_]
    S = np.exp(np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], 1).astype(np.float64)); o = np.argsort(S, 1); Ss = np.take_along_axis(S, o, 1)
    a_, b_ = Ss[:, 2], Ss[:, 1]; op = 1 / (1 + np.exp(-np.asarray(v["opacity"], np.float64))); r = float(cfg["target"])
    bad = (a_ / np.maximum(b_, 1e-12) > float(cfg["ratio"])) | ((cfg["long_cap_m"] > 0) & (s * a_ > cfg["long_cap_m"]))
    sel = sel_reg & bad & (op >= cfg["min_opacity"]); idx = np.nonzero(sel)[0]
    rep = dict(input=a.ply, rows_in=N, cfg=cfg, selected=int(len(idx)), selected_by_region={k: int((sel & m).sum()) for k, m in masks.items()},
               before=spike_stats(v, s, masks))
    imax, imid = o[idx, 2], o[idx, 1]
    A, B = a_[idx], b_[idx]

    def clamp(A, B):                                                        # ratio -> r, a * b kept
        ab = A * B; return np.sqrt(ab * r), np.sqrt(ab / r)
    if cfg["mode"] == "clamp":
        A2, B2 = np.where(A / B > r, clamp(A, B)[0], A), np.where(A / B > r, clamp(A, B)[1], B)
        if cfg["long_cap_m"] > 0:
            A2 = np.minimum(A2, cfg["long_cap_m"] / s)
        new = v.copy(); sc = S.copy(); sc[idx, imax] = A2; sc[idx, imid] = np.maximum(B2, B)
        for i in range(3):
            new[f"scale_{i}"] = np.log(sc[:, i]).astype(new[f"scale_{i}"].dtype)
        out = new; rep["inserted_pieces"] = 0
    else:
        k = np.clip(np.ceil(A / np.maximum(r * B, 1e-12)), 1, cfg["split_max"]).astype(int)
        if cfg["long_cap_m"] > 0:
            k = np.maximum(k, np.clip(np.ceil(s * A / cfg["long_cap_m"]), 1, cfg["split_max"]).astype(int))
        Rm = quat_to_mat(np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], 1)[idx].astype(np.float64))
        ax = Rm[np.arange(len(idx)), :, imax]                                # long axis (dataset frame)
        rows = []; keep = np.ones(N, bool); keep[idx] = False
        for kk in np.unique(k):
            m = k == kk; ii = idx[m]; Ap = A[m] / kk; Bp = B[m]; hi = Ap / Bp > r
            A3, B3 = np.where(hi, clamp(Ap, Bp)[0], Ap), np.where(hi, clamp(Ap, Bp)[1], Bp)
            for j_ in range(kk):
                off = ((j_ + 0.5) / kk - 0.5) * 2 * np.sqrt(3) * A[m]
                p = v[ii].copy(); p["x"] = p["x"] + off * ax[m, 0]; p["y"] = p["y"] + off * ax[m, 1]; p["z"] = p["z"] + off * ax[m, 2]
                sc = S[ii].copy(); sc[np.arange(len(ii)), imax[m]] = A3; sc[np.arange(len(ii)), imid[m]] = B3
                for i in range(3):
                    p[f"scale_{i}"] = np.log(sc[:, i]).astype(p[f"scale_{i}"].dtype)
                rows.append(p)
        out = np.concatenate([v[keep]] + rows); rep["inserted_pieces"] = int(sum(len(x) for x in rows)); rep["split_k_hist"] = {int(x): int((k == x).sum()) for x in np.unique(k)}
    rep["rows_out"] = int(len(out))
    rep["after"] = spike_stats(out, s, regions_of(out, a, cfg, s, R, t))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); PlyData([PlyElement.describe(out, "vertex")], text=False).write(a.out)
    json.dump(rep, open(os.path.splitext(a.out)[0] + "_needles.json", "w"), indent=1); print("NEEDLES " + json.dumps({k: v_ for k, v_ in rep.items() if k != "cfg"}), flush=True)


if __name__ == "__main__":
    main()
