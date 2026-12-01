"""Versioned prompts of the vision-language stage, v4 (scripts/object_layers/vlm.py --prompts v4). Change text -> bump VERSION
(the response cache is keyed by a hash of system + prompt text + image bytes + model).

v4: part-based shape language (scripts/object_layers/parts.py: whitelisted vocabulary, numbers clipped to ranges, data only)
    for chairs / frames / A-frames / tapered and thin objects, and the render-compare-fix prompt (FIX) of the refine loop.
    SYSTEM, SELECT and REVIEW are v3's text unchanged (cached answers stay valid)."""
import prompts_v3 as _V3

VERSION = "v4"
SYSTEM = _V3.SYSTEM
SELECT = _V3.SELECT
REVIEW = _V3.REVIEW

VOCAB = """Recipe frame: x along the box's longer horizontal side, y along the shorter one, z up (z = 0 is the floor). Positions are
FRACTIONS of the box: x, y in [0, 1], z in [0, 1] of the height. Thicknesses / diameters ending in _m are METRES.
Which end of the box is x = 0 is unknown to you: be self-consistent (the fit tries the mirror images and refines overall
yaw / position / scale; you describe shape and relative layout).
Part types (every key shown; omitted keys take defaults; anything else is ignored):
  {"type":"block", "center":[x,y], "size":[sx,sy], "z":[z0,z1], "yaw_deg":0}            solid upright box (also "slab" / "seat":
                                                                                         a thin horizontal board, same keys)
  {"type":"tapered_block", "center":[x,y], "size":[sx,sy], "z":[z0,z1], "top_scale":[ax,ay], "yaw_deg":0}   top = size x top_scale
  {"type":"cylinder", "center":[x,y], "diameter":d, "z":[z0,z1]}                         upright; d = fraction of the box's x size
  {"type":"rod", "p0":[x,y,z], "p1":[x,y,z], "diameter_m":0.02}                          straight bar / tube / pole / leg between two points
  {"type":"legs", "count":4, "layout":"rect"|"circle", "center":[x,y], "span":[sx,sy], "z":[z0,z1], "diameter_m":0.025, "splay_deg":0}
        legs whose tops sit on the corners of a span rectangle (or a circle of diameter span[0]); splay = feet spread outward
  {"type":"star_base", "center":[x,y], "radius":r, "arms":5, "z_top":0.08, "arm_width_m":0.04, "arm_thickness_m":0.03,
        "column_top_z":0.45, "column_diameter_m":0.05, "casters":true, "caster_m":0.05}   office-chair base + gas column; r = fraction of x size
  {"type":"panel", "center":[x,y], "z0":z, "along":"x"|"y", "width":w, "height":h, "thickness_m":0.02, "lean_toward":"+x"|"-x"|"+y"|"-y"|"none", "tilt_deg":0}
        thin board: center = middle of its BOTTOM edge at height z0, width w (fraction of the side it runs along), vertical
        rise h (fraction of the height); it leans toward lean_toward (perpendicular to `along`) by tilt_deg from vertical.
        "backrest" = same keys (a chair back leans AWAY from the seat).
  {"type":"frame", ...panel keys..., "bar_m":0.025, "crossbars":0}                       hollow panel: only its outer bars (+ horizontal crossbars)
  {"type":"armrests", "center":[x,y], "along":"x"|"y", "length":l, "separation":s, "z":z, "width_m":0.05, "thickness_m":0.03, "posts":true, "post_z0":0.4}
        two parallel arms of length l (fraction of the `along` side), s apart (fraction of the other side), top at height z,
        each with a vertical post down to post_z0
  {"type":"aframe", "center":[x,y], "ridge_along":"x"|"y", "length":l, "height":h, "apex_deg":40, "thickness_m":0.015}
        two hinged boards leaning against each other: ridge (hinge) on top at height h, boards meet the floor apex-angle apart
Every part may carry "material": "<id>". Use up to ~20 parts; parts may overlap (they are united)."""

_E = lambda txt: txt.replace("{", "{{").replace("}", "}}")   # VOCAB holds JSON braces: escaped inside the .format() templates

RECIPE = """The {n_cut} images show the same free-standing object from several robot viewpoints, cut out on a black background
(the cut-out mask can be slightly loose or clip a few pixels; thin parts may be partly missing from the mask).
Measured by LiDAR (may be loose by a few cm, and may wrongly include neighbouring things):
  bounding box  X = {bx:.2f} m (longer horizontal side), Y = {by:.2f} m (shorter horizontal side), Z = {bz:.2f} m (height).

Describe the object's 3D SHAPE as a set of parts so that software can rebuild a solid, closed model of it.
""" + _E(VOCAB) + """
Parts you cannot see still exist: a chair has all its legs and a back even if one side is hidden; a box seen from the front
is a full box; a stack continues to the floor. Thin structures (legs, frames, rods) must stay thin: give their real
thickness in metres. Do not fill open space (under a seat, inside a frame, between A-frame boards) with solid parts.

Return JSON with exactly these keys:
{{
 "summary": "<one sentence: what the object is and its main parts>",
 "rests_on_floor": true|false,
 "detection": {{"separate_objects": <int>, "partial": true|false, "extraneous": ["<things in the cutout that are NOT the object>"], "note": "<short>"}},
 "parts": [{{"id": "q0", "type": "...", ...}}],
 "materials": [{{"id": "m0", "description": "<e.g. black fabric>", "pattern": "plain"|"regular"|"irregular", "all_faces_alike": true|false}}],
 "symmetry": {{"mirror_x": true|false, "mirror_y": true|false}},
 "confidence": <0..1 that the parts describe the object well>
}}"""

FIX = """Round {round} of a look-and-fix loop for ONE object. Measured LiDAR box: X = {bx:.2f} m (longer horizontal side),
Y = {by:.2f} m, Z = {bz:.2f} m (height).
Current shape recipe (JSON, rebuilt into a solid, fitted to the LiDAR, textured from the photos):
{recipe}

The sheet: each row is one training camera. LEFT = REAL photo of the object cut out on black, MIDDLE = the REBUILT object
from the same camera on black, RIGHT = silhouette difference (white = both, RED = real object pixels the rebuild MISSES,
BLUE = rebuild pixels where the real object is NOT). Last row: the rebuild from behind and from above (no photo exists there:
judge plausibility only). The real cut-out can include a little floor / background at its edges and can lose thin parts.
Held-out check of the current recipe (other cameras): silhouette IoU {iou}, masked PSNR {psnr} dB.
{history}
Edit the recipe so the rebuilt object matches the real one: missing / extra / wrong parts, proportions, heights, tilts,
thicknesses, open space that was filled. Keep what is already right. Overall position, yaw and scale are fitted
automatically: fix shape and relative layout, not placement.
Allowed in "parts" (v3 "primitives" may stay as they are, or be replaced by parts):
""" + _E(VOCAB) + """

Return JSON: {{"changes": ["<short description of each edit>"], "no_change": true|false, "recipe": {{<the COMPLETE edited recipe, same
top-level keys as the current one: summary, rests_on_floor, detection, parts (and/or primitives), materials, symmetry, confidence>}}}}
Answer "no_change": true (recipe may be omitted) when the rebuild already matches as well as these parts can."""
