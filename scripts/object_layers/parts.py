"""Part-based shape language of the vision-language recipe (prompts_v4): data-only JSON -> solid atoms -> watertight mesh.

The model never writes code. A recipe's "parts" list is validated against a WHITELISTED vocabulary; every number is clipped
to its range, unknown keys / types are ignored (and reported). Each part expands to a few solid atoms with an analytic signed
distance (object_layers.prim_sdf evaluates them next to the v3 primitives), so the same fit / free-space carving / photo
texture path builds the candidate:

  obox   oriented box             c (3), Rm (3x3, columns = local axes), h (3) half extents
  seg    capped cylinder / rod    a (3), b (3), r
  taper  tapered block (upright)  cx, cy, yaw, z0, z1, hb (2) bottom half extents, ht (2) top half extents

Recipe frame (as v3): x along the box's longer horizontal side, y along the shorter one, z up; positions are fractions of the
box (x, y in [0, 1], z in [0, 1] of the height). Thicknesses / diameters are metres (they do not scale with the box).

Vocabulary (VOCAB below lists every key and range):
  slab / seat        horizontal board: center [x,y], size [sx,sy], z [z0,z1], yaw_deg
  block              upright box with explicit height range: center, size, z, yaw_deg
  tapered_block      block whose top is scaled by top_scale [ax, ay]
  cylinder           upright: center, diameter (fraction of the longer side), z
  rod                straight bar from p0 [x,y,z] to p1 [x,y,z], diameter_m
  legs               count, layout rect|circle, center, span [sx,sy], z [z0,z1], diameter_m, splay_deg
  star_base          center, radius, arms, z_top, arm_width_m, arm_thickness_m, column_top_z, column_diameter_m, casters, caster_m
  panel / backrest   thin board: bottom-edge centre [x,y], z0, along x|y, width, height, thickness_m, lean_toward, tilt_deg
  frame              like panel but hollow: outer bars bar_m wide + crossbars
  armrests           center, along x|y, length, separation, z, width_m, thickness_m, posts, post_z0
  aframe             two hinged panels: center, ridge_along x|y, length, height, apex_deg, thickness_m

  python parts.py check <recipe.json>                    validate + list atoms
  python parts.py build <recipe.json> <out.glb> --box X Y Z    standalone watertight textured mesh (trimesh, login-node cheap)
"""
from __future__ import annotations
import json, sys
import numpy as np

F = ("frac", -0.1, 1.1)
POS = lambda lo, hi: ("num", lo, hi)
VOCAB = {
    "slab": dict(center=("xy",), size=("xy+",), z=("z2",), yaw_deg=POS(-90, 90), material=("str",)),
    "seat": dict(center=("xy",), size=("xy+",), z=("z2",), yaw_deg=POS(-90, 90), material=("str",)),
    "block": dict(center=("xy",), size=("xy+",), z=("z2",), yaw_deg=POS(-90, 90), material=("str",)),
    "tapered_block": dict(center=("xy",), size=("xy+",), z=("z2",), top_scale=("pair", 0.15, 1.6), yaw_deg=POS(-90, 90), material=("str",)),
    "cylinder": dict(center=("xy",), diameter=POS(0.01, 1.2), z=("z2",), material=("str",)),
    "rod": dict(p0=("xyz",), p1=("xyz",), diameter_m=POS(0.006, 0.15), material=("str",)),
    "legs": dict(count=("int", 1, 8), layout=("enum", "rect", "circle"), center=("xy",), span=("xy+",), z=("z2",), diameter_m=POS(0.006, 0.12),
                 splay_deg=POS(0, 25), material=("str",)),
    "star_base": dict(center=("xy",), radius=POS(0.05, 0.7), arms=("int", 3, 6), z_top=POS(0.0, 0.3), arm_width_m=POS(0.015, 0.1),
                      arm_thickness_m=POS(0.01, 0.08), column_top_z=POS(0.05, 0.9), column_diameter_m=POS(0.02, 0.12), casters=("bool",),
                      caster_m=POS(0.02, 0.08), material=("str",)),
    "panel": dict(center=("xy",), z0=POS(-0.05, 1.0), along=("enum", "x", "y"), width=POS(0.02, 1.2), height=POS(0.02, 1.1),
                  thickness_m=POS(0.004, 0.12), lean_toward=("enum", "+x", "-x", "+y", "-y", "none"), tilt_deg=POS(0, 75), material=("str",)),
    "frame": dict(center=("xy",), z0=POS(-0.05, 1.0), along=("enum", "x", "y"), width=POS(0.02, 1.2), height=POS(0.02, 1.1),
                  thickness_m=POS(0.004, 0.08), bar_m=POS(0.006, 0.1), crossbars=("int", 0, 4), lean_toward=("enum", "+x", "-x", "+y", "-y", "none"),
                  tilt_deg=POS(0, 75), material=("str",)),
    "armrests": dict(center=("xy",), along=("enum", "x", "y"), length=POS(0.05, 1.1), separation=POS(0.05, 1.1), z=POS(0.05, 1.0),
                     width_m=POS(0.01, 0.12), thickness_m=POS(0.01, 0.08), posts=("bool",), post_z0=POS(0.0, 0.95), material=("str",)),
    "aframe": dict(center=("xy",), ridge_along=("enum", "x", "y"), length=POS(0.05, 1.1), height=POS(0.05, 1.05), apex_deg=POS(8, 140),
                   thickness_m=POS(0.004, 0.08), material=("str",)),
}
VOCAB["backrest"] = VOCAB["panel"]
DEFAULTS = dict(yaw_deg=0.0, top_scale=[1.0, 1.0], diameter_m=0.03, count=4, layout="rect", splay_deg=0.0, radius=0.3, arms=5, z_top=0.08,
                arm_width_m=0.04, arm_thickness_m=0.03, column_top_z=0.45, column_diameter_m=0.05, casters=True, caster_m=0.05, z0=0.0,
                along="x", thickness_m=0.02, lean_toward="none", tilt_deg=0.0, bar_m=0.025, crossbars=0, width_m=0.05, posts=True, post_z0=0.4,
                apex_deg=40.0, ridge_along="x", material="m0", z=[0.0, 1.0])
MAX_PARTS, MAX_ATOMS = 40, 160
LEGACY = ("cuboid", "cylinder", "wedge", "plate")


def _num(v, lo, hi):
    x = float(v)
    if not np.isfinite(x):
        raise ValueError("not finite")
    return float(np.clip(x, lo, hi))


def validate(parts):
    """-> (clean parts, problems). Only whitelisted types / keys survive; numbers are clipped to their ranges."""
    out, bad = [], []
    for k, q in enumerate((parts or [])[:MAX_PARTS]):
        if not isinstance(q, dict) or q.get("type") not in VOCAB:
            bad.append(f"part {k}: unknown type {q.get('type') if isinstance(q, dict) else type(q).__name__}"); continue
        spec = VOCAB[q["type"]]; p = {"type": q["type"], "id": str(q.get("id", f"q{k}"))[:24]}
        try:
            for key, sp in spec.items():
                v = q.get(key, DEFAULTS.get(key))
                if v is None:
                    raise ValueError(f"missing {key}")
                kind = sp[0]
                if kind == "xy":
                    p[key] = [_num(v[0], *F[1:]), _num(v[1], *F[1:])]
                elif kind == "xy+":
                    p[key] = [_num(v[0], 0.005, 1.2), _num(v[1], 0.005, 1.2)]
                elif kind == "xyz":
                    p[key] = [_num(v[0], *F[1:]), _num(v[1], *F[1:]), _num(v[2], -0.05, 1.1)]
                elif kind == "z2":
                    z0, z1 = _num(v[0], -0.05, 1.1), _num(v[1], -0.05, 1.1); p[key] = [min(z0, z1), max(z0, z1, min(z0, z1) + 0.005)]
                elif kind == "pair":
                    p[key] = [_num(v[0], sp[1], sp[2]), _num(v[1], sp[1], sp[2])]
                elif kind == "num":
                    p[key] = _num(v, sp[1], sp[2])
                elif kind == "int":
                    p[key] = int(np.clip(int(round(float(v))), sp[1], sp[2]))
                elif kind == "enum":
                    if str(v) not in sp[1:]:
                        raise ValueError(f"{key}={v!r} not in {sp[1:]}")
                    p[key] = str(v)
                elif kind == "bool":
                    p[key] = bool(v)
                elif kind == "str":
                    p[key] = str(v)[:24]
        except (ValueError, TypeError, IndexError, KeyError) as e:
            bad.append(f"part {k} ({q.get('type')}): {e}"); continue
        out.append(p)
    return out, bad


# ------------------------------------------------------------------ expansion to atoms (object frame, metres)
def _rot_z(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def expand(parts, B, vec, H):
    """parts (validated) -> atoms. B = (bx, by) box size along recipe x / y (m), vec(x, y) maps a recipe direction / offset to
    the local frame (mirror / axis swap), H = height (m)."""
    atoms = []
    P2 = lambda xy: np.array(vec((xy[0] - 0.5) * B[0], (xy[1] - 0.5) * B[1]))
    D2 = lambda d: np.array(vec(*{"+x": (1, 0), "-x": (-1, 0), "+y": (0, 1), "-y": (0, -1), "x": (1, 0), "y": (0, 1)}[d]), float)
    ang = lambda d: float(np.arctan2(*D2(d)[::-1]))
    L_of = lambda along: B[0] if along == "x" else B[1]                     # recipe fraction of this side -> metres

    def obox(c, R, h, mat):
        atoms.append(dict(type="obox", c=np.asarray(c, float), Rm=np.asarray(R, float), h=np.maximum(np.asarray(h, float), 0.002), material=mat))

    def seg(a, b, r, mat):
        atoms.append(dict(type="seg", a=np.asarray(a, float), b=np.asarray(b, float), r=max(float(r), 0.003), material=mat))

    def board(c_bottom, along, width, height_m, thick, lean, tilt, mat, hollow=None):
        """thin board standing on its bottom edge (centre c_bottom, 3D), width along `along`, leaning toward `lean` by tilt."""
        ea = D2(along); ea3 = np.r_[ea, 0.0]; en = np.r_[-ea[1], ea[0], 0.0]; t = 0.0
        if lean != "none" and abs(np.r_[D2(lean), 0.0] @ ea3) < 0.5:       # lean perpendicular to the width (else: upright)
            en = np.r_[D2(lean), 0.0]; t = np.radians(tilt)
        up = np.cos(t) * np.array([0, 0, 1.0]) + np.sin(t) * en
        nrm = np.cross(ea3, up); nrm /= max(np.linalg.norm(nrm), 1e-9); length = height_m / max(np.cos(t), 0.2)
        R = np.stack([ea3, nrm, up], 1)
        if hollow is None:
            obox(c_bottom + up * length / 2, R, (width / 2, thick / 2, length / 2), mat); return
        bar, ncross = hollow
        for s_ in (-1, 1):                                                  # side posts
            obox(c_bottom + ea3 * s_ * (width / 2 - bar / 2) + up * length / 2, R, (bar / 2, thick / 2, length / 2), mat)
        for f in [0.0, 1.0] + [(i + 1) / (ncross + 1) for i in range(ncross)]:   # bottom, top, crossbars
            zc = np.clip(f * length, bar / 2, length - bar / 2)
            obox(c_bottom + up * zc, R, (width / 2, thick / 2, bar / 2), mat)

    for p in parts:
        ty = p["type"]; m = p.get("material", "m0")
        if ty in ("slab", "seat", "block", "tapered_block"):
            c = P2(p["center"]); z0, z1 = p["z"][0] * H, p["z"][1] * H; sx, sy = vec(p["size"][0] * B[0], p["size"][1] * B[1])
            sx, sy = abs(sx), abs(sy); yaw = np.radians(p.get("yaw_deg", 0.0))
            if ty == "tapered_block":
                ax, ay = p["top_scale"]; ax, ay = (ax, ay) if abs(vec(1, 0)[0]) > 0.5 else (ay, ax)
                atoms.append(dict(type="taper", cx=c[0], cy=c[1], yaw=yaw, z0=z0, z1=max(z1, z0 + 0.005), hb=np.array([sx / 2, sy / 2]),
                                  ht=np.array([ax * sx / 2, ay * sy / 2]), material=m))
            else:
                obox(np.r_[c, (z0 + z1) / 2], _rot_z(yaw), (sx / 2, sy / 2, max(z1 - z0, 0.004) / 2), m)
        elif ty == "cylinder":
            c = P2(p["center"]); seg(np.r_[c, p["z"][0] * H], np.r_[c, p["z"][1] * H], p["diameter"] * max(B) / 2, m)
        elif ty == "rod":
            a_ = np.r_[P2(p["p0"][:2]), p["p0"][2] * H]; b_ = np.r_[P2(p["p1"][:2]), p["p1"][2] * H]; seg(a_, b_, p["diameter_m"] / 2, m)
        elif ty == "legs":
            c = P2(p["center"]); z0, z1 = p["z"][0] * H, p["z"][1] * H; n = p["count"]; r = p["diameter_m"] / 2
            sx, sy = (abs(x) for x in vec(p["span"][0] * B[0], p["span"][1] * B[1]))
            if p["layout"] == "rect" and n == 4:
                tops = [np.r_[c + [i * sx / 2, j * sy / 2], z1] for i in (-1, 1) for j in (-1, 1)]
            elif p["layout"] == "rect" and n == 2:
                tops = [np.r_[c + [i * sx / 2, 0.0], z1] for i in (-1, 1)] if sx >= sy else [np.r_[c + [0.0, j * sy / 2], z1] for j in (-1, 1)]
            else:
                rr = max(sx, sy) / 2; tops = [np.r_[c + rr * np.array([np.cos(2 * np.pi * k / n), np.sin(2 * np.pi * k / n)]), z1] for k in range(n)]
            sp = np.tan(np.radians(p["splay_deg"])) * (z1 - z0)
            for tp in tops:
                d = tp[:2] - c; d = d / max(np.linalg.norm(d), 1e-9); seg(np.r_[tp[:2] + d * sp, z0 + r], tp, r, m)
        elif ty == "star_base":
            c = P2(p["center"]); R_ = p["radius"] * max(B); zt = p["z_top"] * H; th = p["arm_thickness_m"]; cm = p.get("caster_m", 0.05) if p["casters"] else 0.0
            za = max(zt - th / 2, cm + th / 2)
            for k in range(p["arms"]):
                a = 2 * np.pi * k / p["arms"]; d = np.array([np.cos(a), np.sin(a)])
                obox(np.r_[c + d * R_ / 2, za], _rot_z(a), (R_ / 2, p["arm_width_m"] / 2, th / 2), m)
                if p["casters"]:
                    e = np.r_[c + d * (R_ - cm / 2), 0.0]; seg(e + [0, 0, 0.002], e + [0, 0, cm], cm / 2, m)
            seg(np.r_[c, za], np.r_[c, p["column_top_z"] * H], p["column_diameter_m"] / 2, m)
        elif ty in ("panel", "backrest", "frame"):
            c = np.r_[P2(p["center"]), p["z0"] * H]; w = p["width"] * L_of(p["along"])
            board(c, p["along"], w, p["height"] * H, p["thickness_m"], p["lean_toward"], p["tilt_deg"], m,
                  hollow=(p["bar_m"], p["crossbars"]) if ty == "frame" else None)
        elif ty == "armrests":
            c = P2(p["center"]); ea = np.r_[D2(p["along"]), 0.0]; en = np.r_[-ea[1], ea[0], 0.0]
            ln = p["length"] * L_of(p["along"]); sep = p["separation"] * L_of("y" if p["along"] == "x" else "x"); z = p["z"] * H
            for s_ in (-1, 1):
                cc = np.r_[c, 0.0] + en * s_ * sep / 2; R = np.stack([ea, en, [0, 0, 1.0]], 1)
                obox(cc + [0, 0, z - p["thickness_m"] / 2], R, (ln / 2, p["width_m"] / 2, p["thickness_m"] / 2), m)
                if p["posts"]:
                    seg(cc + [0, 0, p["post_z0"] * H], cc + [0, 0, z - p["thickness_m"] / 2], min(p["width_m"], 0.05) / 2, m)
        elif ty == "aframe":
            c = P2(p["center"]); ea = D2(p["ridge_along"]); en = np.r_[-ea[1], ea[0], 0.0]; h = p["height"] * H; ln = p["length"] * L_of(p["ridge_along"])
            half = np.radians(p["apex_deg"]) / 2; foot = h * np.tan(half)
            for s_ in (-1, 1):                                              # each panel: bottom edge on the floor, leaning to the ridge
                cb = np.r_[c, 0.0] + en * s_ * foot; up = np.array([0, 0, 1.0]) * np.cos(half) - en * s_ * np.sin(half)
                ea3 = np.r_[ea, 0.0]; nrm = np.cross(ea3, up); length = h / np.cos(half)
                obox(cb + up * length / 2, np.stack([ea3, nrm, up], 1), (ln / 2, p["thickness_m"] / 2, length / 2), m)
    return atoms[:MAX_ATOMS]


# ------------------------------------------------------------------ signed distances
def _box_sdf(q, h):
    d = np.abs(q) - h
    return np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(1), 0)


def atom_sdf(at, P):
    ty = at["type"]
    if ty == "obox":
        return _box_sdf((P - at["c"]) @ at["Rm"], at["h"])
    if ty == "seg":
        a, b, r = at["a"], at["b"], at["r"]; ba = b - a; L = max(np.linalg.norm(ba), 1e-9); u = ba / L
        t = (P - a) @ u; radial = np.linalg.norm((P - a) - np.outer(t, u), axis=1) - r; ax = np.abs(t - L / 2) - L / 2
        return np.minimum(np.maximum(radial, ax), 0) + np.hypot(np.maximum(radial, 0), np.maximum(ax, 0))
    if ty == "taper":
        c, s = np.cos(at["yaw"]), np.sin(at["yaw"]); x, y = P[:, 0] - at["cx"], P[:, 1] - at["cy"]; xp, yp = c * x + s * y, -s * x + c * y
        f = np.clip((P[:, 2] - at["z0"]) / max(at["z1"] - at["z0"], 1e-6), 0, 1)[:, None]; hh = at["hb"] * (1 - f) + at["ht"] * f
        dz = np.abs(P[:, 2] - (at["z0"] + at["z1"]) / 2) - (at["z1"] - at["z0"]) / 2
        d = np.stack([np.abs(xp) - hh[:, 0], np.abs(yp) - hh[:, 1], dz], 1)
        return np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(1), 0)
    raise ValueError(ty)


def atom_normals(at):
    """(face normals, axis) of an atom for texture charts: list of unit vectors; axis set for rods (side = cylinder chart)."""
    if at["type"] == "obox":
        R = at["Rm"]; return [R[:, 0], -R[:, 0], R[:, 1], -R[:, 1], R[:, 2], -R[:, 2]], None
    if at["type"] == "taper":
        R = _rot_z(at["yaw"]); return [R[:, 0], -R[:, 0], R[:, 1], -R[:, 1], R[:, 2]], None
    u = at["b"] - at["a"]; u = u / max(np.linalg.norm(u), 1e-9); return [u, -u], u


def atom_bounds(at):
    if at["type"] == "obox":
        e = np.abs(at["Rm"]) @ at["h"]; return at["c"] - e, at["c"] + e
    if at["type"] == "seg":
        lo = np.minimum(at["a"], at["b"]) - at["r"]; hi = np.maximum(at["a"], at["b"]) + at["r"]; return lo, hi
    r = float(np.hypot(*np.maximum(at["hb"], at["ht"])))
    return np.array([at["cx"] - r, at["cy"] - r, at["z0"]]), np.array([at["cx"] + r, at["cy"] + r, at["z1"]])


def transform(atoms, yaw, t):
    """rigid motion about z (yaw, then shift t = (tx, ty)) of every atom."""
    Rz = _rot_z(yaw); T = np.r_[t, 0.0]; out = []
    for at in atoms:
        q = dict(at)
        if at["type"] == "obox":
            q["c"] = Rz @ at["c"] + T; q["Rm"] = Rz @ at["Rm"]
        elif at["type"] == "seg":
            q["a"] = Rz @ at["a"] + T; q["b"] = Rz @ at["b"] + T
        else:
            c = Rz @ np.r_[at["cx"], at["cy"], 0.0] + T; q["cx"], q["cy"] = c[0], c[1]; q["yaw"] = at["yaw"] + yaw
        out.append(q)
    return out


# ------------------------------------------------------------------ standalone trimesh builder
MATERIAL_RGB = {"black": (0.08, 0.08, 0.09), "grey": (0.5, 0.5, 0.5), "gray": (0.5, 0.5, 0.5), "white": (0.9, 0.9, 0.88), "red": (0.7, 0.2, 0.18),
                "pink": (0.85, 0.55, 0.6), "brown": (0.55, 0.4, 0.25), "tan": (0.8, 0.68, 0.5), "blue": (0.2, 0.3, 0.7), "green": (0.25, 0.55, 0.3),
                "yellow": (0.85, 0.8, 0.3), "silver": (0.7, 0.7, 0.72), "orange": (0.85, 0.5, 0.2)}


def material_rgb(desc):
    d = (desc or "").lower()
    for k, v in MATERIAL_RGB.items():
        if k in d:
            return v
    return (0.6, 0.6, 0.6)


def build_mesh(atoms, vox=0.005, materials=None):
    """atoms -> watertight trimesh (union through a signed-distance grid + marching cubes), vertex colour per nearest atom's
    material (materials: id -> description; a colour word in it picks the colour). Texture from photos is the pipeline's job."""
    import trimesh
    from skimage import measure
    lo = np.min([atom_bounds(a)[0] for a in atoms], 0) - 3 * vox; hi = np.max([atom_bounds(a)[1] for a in atoms], 0) + 3 * vox
    sh = np.ceil((hi - lo) / vox).astype(int) + 1
    g = np.stack(np.meshgrid(*[lo[i] + vox * np.arange(sh[i]) for i in range(3)], indexing="ij"), -1).reshape(-1, 3)
    D = np.stack([atom_sdf(a, g) for a in atoms], 1); f = D.min(1).reshape(sh)
    v, fc, _, _ = measure.marching_cubes(f, 0.0, allow_degenerate=False); V = lo + v * vox; m = trimesh.Trimesh(V, fc, process=True)
    trimesh.repair.fix_normals(m)
    if m.volume < 0:
        m.invert()
    k = np.stack([atom_sdf(a, np.asarray(m.vertices)) for a in atoms], 1).argmin(1)
    col = np.array([material_rgb((materials or {}).get(atoms[i]["material"], atoms[i]["material"])) for i in k])
    m.visual.vertex_colors = np.c_[np.clip(col * 255, 0, 255).astype(np.uint8), np.full(len(col), 255, np.uint8)]
    return m


def recipe_atoms(rec, box):
    """standalone: recipe + LiDAR box (bx >= by, H) -> atoms in a box-centred frame (no mirror, no fit)."""
    parts, bad = validate(rec.get("parts", [])); bx, by, H = box
    return expand(parts, (bx, by), lambda x, y: (x, y), H), bad


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["check", "build"]); ap.add_argument("recipe"); ap.add_argument("out", nargs="?")
    ap.add_argument("--box", type=float, nargs=3, default=[0.6, 0.5, 1.0]); ap.add_argument("--vox", type=float, default=0.006)
    a = ap.parse_args(); rec = json.load(open(a.recipe)); at, bad = recipe_atoms(rec, a.box)
    print(json.dumps(dict(atoms=len(at), types={t: sum(x["type"] == t for x in at) for t in ("obox", "seg", "taper")}, problems=bad)))
    if a.cmd == "build":
        m = build_mesh(at, a.vox, {q.get("id"): q.get("description") for q in rec.get("materials", [])}); m.export(a.out)
        print(json.dumps(dict(out=a.out, watertight=bool(m.is_watertight), vertices=len(m.vertices), volume_l=round(float(m.volume) * 1000, 2))))
