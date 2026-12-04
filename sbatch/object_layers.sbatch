#!/bin/bash
# Layered, object-centric scene (scripts/object_layers/object_layers.py + vlm.py; config block object_layers):
#   prep       objects (find_objects.py), orbit cameras, base-splat depth at the training frames      (as mv_prior.sbatch stage 0)
#   detect     image detection (Grounding-DINO + SAM 2.1 on the training frames, detect_objects.py) lifted with the splat
#              depth, multi-view voted, merged with the LiDAR clusters -> <D>/objects_det.{json,npz,png}; used by every later
#              stage when object_layers.detect.enable                                                  [GPU, venv-seg]
#   assets     BiRefNet crops + image-to-3D assets of every object (mv_asset_gen.py, TRELLIS)          [GPU]
#   evidence   per object: cleaned LiDAR cluster, views, measured free space / seen surface, VLM crops [CPU]
#   recipe     vision-language shape recipe + detection check (vlm.py; needs internet + key file)      [HTTP]
#              + the part-based v4 recipe (prompts_v4.py / parts.py) when object_layers.vlm.recipe_v4
#   refine     render-compare-fix loop: best first recipe on held-out views, then object_layers.vlm.refine_rounds rounds of
#              vlm.py fix (real cut-out | rebuilt | silhouette diff -> edited recipe) + object_layers.py refine (kept only if
#              held-out IoU improves) -> vlm/recipe_best_obj<id>.json                                    [CPU, HTTP]
#   candidates primitive fit and generated mesh, both carved + textured from real photos, sheets       [CPU]
#   select     vision-language choice between the candidates                                           [HTTP]
#   finalize   final meshes (+ review rounds: vlm.py review -> edits -> finalize), GLB / USD            [CPU, HTTP]
#   floor      floor texture completed under / behind the objects, flat floor gaussians               [GPU]
#   compose    background splat + floor + object meshes as surface gaussians -> <E>/<NAME>_layers[_TAG]{,_refaxes}.ply
#   clean      scene cleanup of the composed PLY (scene_clean.py): floor rebuild (object_layers.floor_rebuild) + background
#              cleanup far from the trajectory (object_layers.bg_clean)                                 [GPU]
#   needles    needle / pin smoothing (object_layers.needles: needle_fix.py) -> <E>/<NAME>_layers[_TAG]{,_refaxes}.ply
#   bgrefine   background far from the trajectory (object_layers.bg_refine: bg_refine.py): needle clamp, haze, SH damping of
#              grazing-only gaussians, Difix novel-view distillation of the background rows only (needles then write *_prebg.ply)
#   haze       haze shell around the meshed objects (object_layers.haze: haze_clean.py): free-space carving of band gaussians in
#              front of the mesh / LiDAR surface, speckle recolour of the mesh-surface tier, mask-guided band fine-tune (SAM masks)
#   eval       live SuperSplat: on-path both sort modes, orbit montages before / after, off-path moves
#   WHY=... scripts/sub.sh -A pi_donghyunkim_umass_edu -o logs/%x-%j.out sbatch/object_layers.sbatch configs/<seq>.yaml
# Env: COMPOSED / CLEAN_ARGS / CLEAN_STATS / CLEAN_MAP (clean stage, see there), NEEDLES_ENABLE=0|1 (overrides the config), VLM_ENABLE=0 (no API calls at all, cache unused), NAME (input <E>/<NAME>.ply), IN, TAG, REF_NAME (objects / orbit source), ASSET_GEN (asset dir to reuse), STAGES (subset, in
#      order), IDS (debug: "--ids 3 4"), FORCE=1 (redo from candidates), MOVES, EVERY_OFF. No per-object arguments are needed.
# The HTTP stages are skipped (cache still used) when the node has no route to the API: run them on a node with internet
#   STAGES="recipe" bash sbatch/object_layers.sbatch <cfg>      (tiny client, no compute)   and resubmit; every stage is idempotent.
#SBATCH -J obj-layers
#SBATCH -p gpu-highvram,gpu-preempt-highvram
#SBATCH --gres=gpu:1
#SBATCH --exclude=gpu010,gpu035
#SBATCH --constraint=a100|a40|l40s
#SBATCH -c 12
#SBATCH --mem=96G
#SBATCH -t 06:00:00
set -euo pipefail
CFG="$1"
REPO="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$REPO"; source env/cear_env.sh >/dev/null
CPUPY="$CEAR_VENV/bin/python"; SPY="$CEAR_WS/venv-gsplat/bin/python"; GPY="$THREEDGRUT_DIR/.venv/bin/python"
MPY="${MV_VENV:-$CEAR_WS/venv-mv}/bin/python"; TPY="${TRELLIS_VENV:-$CEAR_WS/venv-trellis}/bin/python"; IPY="${INPAINT_VENV:-$CEAR_WS/venv-inpaint}/bin/python"
SEGPY="${SEG_VENV:-$CEAR_WS/venv-seg}/bin/python"; VPY="${VIEWER_VENV:-$CEAR_WS/venv-viewer}/bin/python"; LPY="${VLM_VENV:-$CEAR_WS/venv-vlm}/bin/python"; PIQ_LIB="${PIQ_LIB:-$CEAR_WS/pylib-piq}"
export HF_HOME="${HF_HOME:-$CEAR_WS/hf-cache}" HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export PLAYWRIGHT_BROWSERS_PATH="${PLAYWRIGHT_BROWSERS_PATH:-$CEAR_WS/playwright-browsers}" TORCH_HOME="${TORCH_HOME:-$CEAR_WS/torch-cache}"
get() { "$CPUPY" scripts/cfg_get.py "$CFG" "$@"; }
OUT="$(get paths.out_root)"; P="$OUT/pipeline"; E="$OUT/exports"; FRAME="$(get pipeline.export_frame_model "")"
NAME="${NAME:-viewer_ibr70k_wd_clean_ft2_solid3_floor}"; IN="${IN:-$E/$NAME.ply}"; TAG="${TAG:-}"
D="$P/object_priors/$NAME"; T="$D/layers${TAG:+_$TAG}"; AG="${ASSET_GEN:-$D/asset_gen}"; IV="$P/ibr_views"
OUTPLY="${OUTPLY_OVERRIDE:-$E/${NAME}_layers${TAG:+_$TAG}.ply}"   # OUTPLY_OVERRIDE: evaluate any finished PLY against NAME (STAGES=eval)
DATA="$P/onpath/data_orig"; TEST="$P/onpath/test"; RT="$P/viewer_bench/reference_dataset"
CLOUD="$P/offpath/depth/lidar_static.ply"; [ -f "$CLOUD" ] || CLOUD="$P/depth_cloud.ply"
SO=scripts/solidify_unseen.py; OL=scripts/object_layers/object_layers.py; VL=scripts/object_layers/vlm.py; VS=(scripts/viewer_shots.py --engine current)
MOVES="${MOVES:-0 -0.3 1.0;0 -0.6 1.5}"; EVERY_OFF="${EVERY_OFF:-40}"
STAGES="${STAGES:-prep detect assets evidence recipe refine candidates select finalize floor compose clean needles bgrefine haze meshes eval}"
has() { [[ " $STAGES " == *" $1 "* ]]; }; need() { [ ! -e "$1" ]; }; needt() { [ "${FORCE:-0}" = 1 ] || [ ! -e "$1" ]; }
hostname; date; (nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo "no GPU"); mkdir -p "$T" "$D" logs
module load cuda/12.4.1 gcc/9.4.0 2>/dev/null || true; module list 2>&1 | tail -2
command -v nvcc >/dev/null && export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")" TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
[ "$(get object_layers.enable 1)" = 1 ] || { echo "object_layers.enable = false: skipped"; exit 0; }
[ -f "$IN" ] || { echo "missing input $IN"; exit 1; }
"$CPUPY" - "$CFG" "$T/config.json" <<'PY'
import json, sys
sys.path.insert(0, "scripts"); import pose_utils as pu
json.dump(pu.load_config(sys.argv[1]).get("object_layers", {}) or {}, open(sys.argv[2], "w"), indent=1)
PY
OBJ="$D/objects"; DET="${DET:-$D/objects_det}"   # DET: another detection run (prefix), e.g. a re-lift with new settings
if [ "$(get object_layers.detect.enable 0)" = 1 ]; then OBJ="$DET"; fi
DD="${DETECT_DIR:-$D/detect}"   # DETECT_DIR: a fresh segmentation (e.g. after a vocabulary change); PREV_DET: earlier detection (stable ids)
SEGA=(); [ "$OBJ" = "$DET" ] && SEGA=(--seg-dir "$DD/seg")
COMMON=(--dir "$T" --cfg-json "$T/config.json" --objects "$OBJ" "${SEGA[@]}" --sim3-json "$P/sim3.json" --dataset "$DATA" --splat-depth-dir "$D/depth" --gen-dir "$AG")
VLM=(--dir "$T" --model "$(get object_layers.vlm.model claude-opus-5-5)" --effort "$(get object_layers.vlm.effort high)" --cache-dir "$CEAR_WS/vlm-cache")
vlm_on() { [ "${VLM_ENABLE:-1}" = 1 ] && [ "$(get object_layers.vlm.enable 1)" = 1 ] && [ "$(get "object_layers.vlm.$1" 1)" != 0 ] && [ -x "$LPY" ]; }
echo "== $NAME TAG=${TAG:-<none>} stages: $STAGES"; echo "python: $TPY ($("$TPY" --version 2>&1))"

if has prep; then   # objects + orbit cameras are geometry (taken from REF_NAME's dir when given), depth of the input at the training frames
  RD="$P/object_priors/${REF_NAME:-$NAME}"
  for f in objects.json objects.npz objects.png; do [ -e "$D/$f" ] || [ ! -e "$RD/$f" ] || cp "$RD/$f" "$D/$f"; done
  [ -e "$D/orbit" ] || [ ! -d "$RD/orbit" ] || cp -r "$RD/orbit" "$D/orbit"
  GTM="$OUT/colmap_train/sparse/0"
  need "$D/objects.json" && [ -f "$CLOUD" ] && [ -d "$GTM" ] && "$CPUPY" scripts/find_objects.py --cloud "$CLOUD" --gt-model "$GTM" --out "$D/objects"
  [ -f "$D/objects.json" ] || { echo "no free-standing objects detected / no LiDAR cloud: nothing to do"; exit 0; }
  need "$D/orbit/sparse/0/images.txt" && "$CPUPY" "$SO" orbit --objects "$D/objects" --sim3-json "$P/sim3.json" --dataset "$DATA" --cloud "$CLOUD" --out "$D/orbit"
  need "$D/depth" && "$SPY" scripts/render_ply_depth.py --ply "$IN" --dataset "$DATA" --out-dir "$D/depth"
fi
if has detect && [ "$OBJ" = "$DET" ]; then
  [ -x "$SEGPY" ] || bash env/make_seg_venv.sh
  need "$DD/segment.json" && "$SEGPY" scripts/object_layers/detect_objects.py segment --dataset "$DATA" --out-dir "$DD" --cfg-json "$T/config.json"
  # additive second pass (object_layers.detect.extra: short prompt, own thresholds) -> $DD/seg_extra, unioned with seg/ by the lift
  if [ -n "$(get object_layers.detect.extra.objects "")" ]; then
    need "$DD/segment_extra.json" && "$SEGPY" scripts/object_layers/detect_objects.py segment --extra --dataset "$DATA" --out-dir "$DD" --cfg-json "$T/config.json"
  fi
  needt "$DET.json" && "$CPUPY" scripts/object_layers/detect_objects.py lift --dataset "$DATA" --out-dir "$DD" --cfg-json "$T/config.json" \
    --splat-depth-dir "$D/depth" --sim3-json "$P/sim3.json" --lidar-objects "$D/objects" --cloud "$CLOUD" --out "$DET" \
    ${PREV_DET:+--prev "$PREV_DET"} | grep -E "DETECT|Error|Traceback" || true
fi
if [ ! -f "$OBJ.json" ]; then   # e.g. STAGES=eval of another PLY: the LiDAR objects are enough
  if has assets || has evidence; then echo "missing $OBJ.json (run the detect stage)"; exit 1; fi
  OBJ="$D/objects"; SEGA=(); COMMON=(--dir "$T" --cfg-json "$T/config.json" --objects "$OBJ" --sim3-json "$P/sim3.json" --dataset "$DATA" --splat-depth-dir "$D/depth" --gen-dir "$AG")
fi
GEN_ARGS="${GEN_ARGS:-$(get object_layers.assets.crop_args "")}"
if has assets; then
  [ -x "$MPY" ] || { echo "venv-mv missing: sbatch/mv_venv.sbatch"; exit 1; }
  # incremental: objects without crops yet (new detections in a reused asset dir) get crops + generation; existing ones are reused
  # ASSET_IDS="<id> ...": only these objects get crops + generation (e.g. the new ids of an additive re-detection, in a fresh ASSET_GEN dir)
  NEWIDS="${ASSET_IDS:-}"; [ -z "$NEWIDS" ] && [ -f "$AG/crops.json" ] && NEWIDS=$("$CPUPY" -c "import json,sys; c={x['id'] for x in json.load(open(sys.argv[1]))}; print(' '.join(str(o['id']) for o in json.load(open(sys.argv[2]))['objects'] if o['id'] not in c))" "$AG/crops.json" "$OBJ.json")
  if [ ! -f "$AG/crops.json" ] || [ -n "$NEWIDS" ]; then
    echo "[assets] crops for: ${NEWIDS:-all}"
    "$MPY" scripts/object_priors/mv_asset_gen.py crops --objects "$OBJ" --sim3-json "$P/sim3.json" --dataset "$DATA" \
      --splat-depth-dir "$D/depth" --out-dir "$AG" ${GEN_ARGS:-} ${NEWIDS:+--ids $NEWIDS}
    rm -f "$AG/generate.json" "${HY_GEN:-$D/asset_gen_hunyuan}/generate_hy.json"   # per-object outputs that exist are reused
  fi
  need "$AG/generate.json" && TORCH_HOME="$CEAR_WS/torch-hub" "$TPY" scripts/object_priors/mv_asset_gen.py generate --out-dir "$AG" ${TRELLIS_ARGS:-}
fi
export HY3DGEN_MODELS="$CEAR_WS/hy3dgen-cache"   # Hunyuan3D copies its weights here (default would be ~/.cache: never $HOME)
HYD="${HY_GEN:-$D/asset_gen_hunyuan}"; HPY="${HUNYUAN_VENV:-$CEAR_WS/venv-hunyuan}/bin/python"
if has assets && [ "$(get object_layers.hunyuan 1)" = 1 ] && [ -x "$HPY" ] && [ -d "$CEAR_WS/Hunyuan3D-2.1" ]; then   # second generator
  need "$HYD/generate_hy.json" && HF_HUB_OFFLINE=0 "$HPY" scripts/object_priors/mv_asset_gen.py generate_hy --crops-dir "$AG" --out-dir "$HYD" || echo "hunyuan generation failed: TRELLIS only"
fi
[ -d "$HYD" ] && [ "${HUNYUAN:-1}" = 1 ] && COMMON+=(--extra-gen-dir "$HYD")
if has evidence; then
  if [ ! -e "$T/evidence.json" ]; then "$TPY" "$OL" evidence "${COMMON[@]}" ${IDS:-}
  else "$TPY" "$OL" evidence "${COMMON[@]}" ${IDS:-} --missing-crops; fi   # incremental: objects without VLM crops / evidence yet
fi
if has recipe && vlm_on recipe; then
  "$LPY" "$VL" recipe "${VLM[@]}" ${IDS:-} || true
  # detection check: clusters the model sees as several objects / a partial object are split / merged, then described again
  "$TPY" "$OL" evidence "${COMMON[@]}" --apply-detection ${IDS:-} && "$LPY" "$VL" recipe "${VLM[@]}" ${IDS:-} || true
  if vlm_on recipe_v4; then "$LPY" "$VL" recipe "${VLM[@]}" --prompts v4 --out-prefix recipe4 ${IDS:-} || true; fi
fi
if has refine && vlm_on recipe && vlm_on refine; then
  NRF="$(get object_layers.vlm.refine_rounds 3)"
  "$TPY" "$OL" refine "${COMMON[@]}" --round 0 ${IDS:-} | grep -E "refine|REFINE|Error|Traceback" || true
  for k in $(seq 1 "$NRF"); do
    "$LPY" "$VL" fix "${VLM[@]}" --prompts v4 --round "$k" ${IDS:-} || true
    ls "$T"/vlm/fix_obj*_r"$k".json >/dev/null 2>&1 || { echo "[refine] round $k: no edits returned: loop ends"; break; }
    "$TPY" "$OL" refine "${COMMON[@]}" --round "$k" ${IDS:-} | grep -E "refine|REFINE|Error|Traceback" || true
  done
  [ -x "$LPY" ] && "$LPY" "$VL" cost "${VLM[@]}" | tail -1
fi
if has candidates; then
  needt "$T/candidates.json" && "$TPY" "$OL" candidates "${COMMON[@]}" ${IDS:-}
fi
if has select && vlm_on select; then "$LPY" "$VL" select "${VLM[@]}" ${IDS:-} || true; fi
if has finalize; then
  "$TPY" "$OL" finalize "${COMMON[@]}" --round 1 ${IDS:-}
  NR="$(get object_layers.vlm.review_rounds 2)"
  if vlm_on recipe && [ "$NR" -gt 0 ]; then
    for k in $(seq 1 "$NR"); do
      "$LPY" "$VL" review "${VLM[@]}" --round "$k" ${IDS:-} || true
      [ -f "$T/vlm/review_round$k.json" ] || break
      "$TPY" "$OL" finalize "${COMMON[@]}" --round "$((k + 1))" ${IDS:-}
      "$CPUPY" -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get('edits') else 1)" "$T/vlm/review_round$k.json" || break
    done
  fi
  if [ -x "$LPY" ] && [ -f "$T/vlm/usage.jsonl" ]; then "$LPY" "$VL" cost "${VLM[@]}" && "$TPY" "$OL" finalize "${COMMON[@]}" --round 9 ${IDS:-} >/dev/null; fi
fi
BG="$T/bg_floor.ply"; [ "$(get object_layers.floor_harm_check 0)" = 1 ] || BG="$T/floor_filled.ply"
GATE=(--dir "$T" --cfg-json "$T/config.json" --sim3-json "$P/sim3.json" --ply "$IN" --dataset "$DATA" --splat-depth-dir "$D/depth" --train-stats "$T/train_w_in.npz" --cloud "$CLOUD" ${IDS:-})
# per-gaussian training-view weights of the input / the floor-completed background: compose never removes what the cameras draw
twstats() { [ -f "$2" ] || "$SPY" scripts/clean_haze.py stats --ply "$1" --dataset "$DATA" --stats "$2" | tail -1; }
if has floor; then
  # per-object viewer-exact accept test first (object_layers.max_object_loss_db): the floor is completed only around accepted objects
  twstats "$IN" "$T/train_w_in.npz"; needt "$T/gate.json" && "$SPY" "$OL" gate "${GATE[@]}"
  [ -f "$IV/scene.json" ] || "$CPUPY" scripts/make_lidar_ibr_views.py floor --dataset "$DATA" --cloud "$CLOUD" --sim3-json "$P/sim3.json" --out "$IV/scene.json"
  # shellcheck disable=SC2086
  [ -f "$IV/floor_map.npz" ] || "$SPY" scripts/make_lidar_ibr_views.py views --dataset "$DATA" --cloud "$CLOUD" --sim3-json "$P/sim3.json" \
    --scene-json "$IV/scene.json" --floor-map "$IV/floor_map.npz" --out "$IV/_floor_map_tmp" ${MAP_ARGS:-} 2>&1 | grep -E "^\[ibr\]|IBR_FLOOR_MAP|Error|Traceback" | cut -c1-600
  needt "$T/floor_map.npz" && "$TPY" "$OL" floormap --dir "$T" --cfg-json "$T/config.json" --dataset "$DATA" --sim3-json "$P/sim3.json" --map "$IV/floor_map.npz" --out "$T/floor_map.npz"
  needt "$T/floor_map_inpainted.npz" && "$IPY" scripts/floor_fill_ibr.py inpaint --map "$T/floor_map.npz" --lama-pt "${LAMA_PT:-$CEAR_WS/torch-hub/lama/big-lama.pt}" | tail -2
  needt "$T/floor_filled.ply" && "$SPY" scripts/floor_fill_ibr.py apply --ply "$IN" --map "$T/floor_map_inpainted.npz" --dataset "$DATA" \
    --out-base "$T/floor_base.ply" --out-filled "$T/floor_filled.ply" ${APPLY_ARGS:-} | grep -E "floorfill|FLOOR_FILL" | cut -c1-900
  if [ "$BG" != "$T/floor_filled.ply" ] && needt "$BG"; then
    "$SPY" scripts/fill_harm_ply.py --base "$T/floor_base.ply" --filled "$T/floor_filled.ply" --dataset "$DATA" --out "$BG" | tail -3
  fi
fi
HZ="${HAZE_ENABLE:-$(get object_layers.haze.enable 0)}"; LASTPLY="$OUTPLY"; [ "$HZ" = 1 ] && OUTPLY="${LASTPLY%.ply}_prehaze.ply"
BGR="${BGREFINE_ENABLE:-$(get object_layers.bg_refine.enable 0)}"; FINALPLY="$OUTPLY"; [ "$BGR" = 1 ] && OUTPLY="${FINALPLY%.ply}_prebg.ply"
NEEDLES="${NEEDLES_ENABLE:-$(get object_layers.needles.enable 0)}"; CMPOUT="$OUTPLY"; [ "$NEEDLES" = 1 ] && CMPOUT="${OUTPLY%.ply}_preneedle.ply"
# scene cleanup between compose and the needle clamp (scene_clean.py: floor rebuild + background cleanup, config blocks
# object_layers.floor_rebuild / object_layers.bg_clean); COMPOSED=<ply>: an existing composed PLY (e.g. an earlier TAG's
# output) is cleaned instead of composing; CLEAN_ARGS: extra scene_clean.py flags (variants: "--steps floor", "--set ...")
CLEAN=0; { [ "$(get object_layers.floor_rebuild.enable 0)" = 1 ] || [ "$(get object_layers.bg_clean.enable 0)" = 1 ] || [ -n "${CLEAN_ARGS:-}" ]; } && CLEAN=1
CLEANOUT="$CMPOUT"; [ "$CLEAN" = 1 ] && CMPOUT="${OUTPLY%.ply}_preclean.ply"; [ -n "${COMPOSED:-}" ] && CMPOUT="$COMPOSED"
if has compose && [ -z "${COMPOSED:-}" ]; then
  MAPA=(); [ -f "$BG" ] || { BG="$IN"; MAPA=(--map "$T/floor_map_inpainted.npz"); }   # no floor stage: discs under the objects only
  [ -f "$T/gate.json" ] || { twstats "$IN" "$T/train_w_in.npz"; "$SPY" "$OL" gate "${GATE[@]}"; }
  twstats "$BG" "$T/train_w_bg.npz"
  if [ "$(get object_layers.floaters.enable 0)" = 1 ]; then
    # compose, then floater removal on the background rows only (the inserted mesh / floor gaussians are protected);
    # object_layers.floaters.args = scripts/clean_haze.py clean flags (measured harm restore unless --no-restore)
    RAW="${OUTPLY%.ply}_nofloat.ply"
    needt "$RAW" && "$TPY" "$OL" compose --dir "$T" --cfg-json "$T/config.json" --sim3-json "$P/sim3.json" --ply "$BG" "${MAPA[@]}" --train-stats "$T/train_w_bg.npz" --cloud "$CLOUD" ${IDS:-} --out "$RAW"
    PF=$("$CPUPY" -c "import json,sys; j=json.load(open(sys.argv[1])); print(j['rows_out'] - j['inserted'])" "${RAW%.ply}_layers.json")
    # shellcheck disable=SC2046
    needt "$CMPOUT" && "$SPY" scripts/clean_haze.py clean --ply "$RAW" --dataset "$DATA" --cloud "$CLOUD" --sim3-json "$P/sim3.json" \
      --freespace-grid "$P/freespace/grid/onpath.npz" --protect-from "$PF" --stats "$T/floaters_stats.npz" --out "$CMPOUT" \
      $(get object_layers.floaters.args "") | grep -E "\[haze\] (cand|iter|train|removed|per)"
  else
    needt "$CMPOUT" && "$TPY" "$OL" compose --dir "$T" --cfg-json "$T/config.json" --sim3-json "$P/sim3.json" --ply "$BG" "${MAPA[@]}" --train-stats "$T/train_w_bg.npz" --cloud "$CLOUD" ${IDS:-} --out "$CMPOUT"
  fi
fi
if has clean && [ "$CLEAN" = 1 ] && [ -f "$CMPOUT" ]; then
  # rows compose inserted (meshes, floor under objects) are the last <inserted> rows of the composed PLY: protected
  LJ="${CMPOUT%.ply}_nofloat_layers.json"; [ -f "$LJ" ] || LJ="${CMPOUT%.ply}_layers.json"
  PT=$("$CPUPY" -c "import json,sys; print(json.load(open(sys.argv[1]))['inserted'])" "$LJ" 2>/dev/null || echo 0)
  CMAP="${CLEAN_MAP:-$T/floor_map_inpainted.npz}"; [ -f "$CMAP" ] || CMAP="$IV/floor_map_inpainted.npz"
  # shellcheck disable=SC2086
  { has clean && { [ -n "${COMPOSED:-}" ] || needt "$CLEANOUT"; }; } && "$SPY" scripts/object_layers/scene_clean.py --ply "$CMPOUT" --out "$CLEANOUT" --dir "$T" \
    --map "$CMAP" --dataset "$DATA" --cloud "$CLOUD" --sim3-json "$P/sim3.json" --cfg-json "$T/config.json" --protect-tail "$PT" \
    --stats "${CLEAN_STATS:-$T/train_w_preclean.npz}" ${CLEAN_ARGS:-} 2>&1 | grep -E "\[clean\]|SCENE_CLEAN|Error|Traceback|error" | cut -c1-1500
  CMPOUT="$CLEANOUT"
elif [ "$CLEAN" = 1 ]; then CMPOUT="$CLEANOUT"; fi
if { has compose || has needles || has clean; } && [ "$NEEDLES" = 1 ] && [ -f "$CMPOUT" ]; then
  # needle / pin smoothing on the composed scene (NEEDLE_ARGS: e.g. "--mode clamp" / "--regions all" for variants)
  { has needles || has clean || needt "$OUTPLY"; } && "$TPY" scripts/object_layers/needle_fix.py --ply "$CMPOUT" --out "$OUTPLY" --dir "$T" --sim3-json "$P/sim3.json" \
    --cfg-json "$T/config.json" ${NEEDLE_ARGS:-} | cut -c1-1500
fi
if [ "$BGR" = 1 ]; then   # background refinement of the finished scene (BGR_ARGS: extra bg_refine.py flags, e.g. "--steps smooth")
  [ "$NEEDLES" = 1 ] || OUTPLY="$CMPOUT"                               # no needle step: the composed / cleaned PLY is the input
  if { has compose || has needles || has clean || has bgrefine; } && [ -f "$OUTPLY" ]; then
    # shellcheck disable=SC2086
    { has bgrefine || has needles || has clean || needt "$FINALPLY"; } && "$SPY" scripts/object_layers/bg_refine.py --ply "$OUTPLY" --out "$FINALPLY" --dir "$T" \
      --dataset "$DATA" --sim3-json "$P/sim3.json" --cfg-json "$T/config.json" --work "$T/bg_refine" --cloud "$CLOUD" ${BGR_ARGS:-} 2>&1 | grep -E "\[bgref\]|\[dfx\]|BG_REFINE|Error|Traceback|error" | grep -v "step " | cut -c1-2000
  fi
  OUTPLY="$FINALPLY"
fi
if [ "$HZ" = 1 ]; then   # haze shell around the objects (HZ_ARGS: extra haze_clean.py flags, e.g. "--steps carve" / "--set mask_lambda=0.2")
  [ "$BGR" = 1 ] || [ "$NEEDLES" = 1 ] || OUTPLY="$CMPOUT"
  if { has compose || has needles || has clean || has bgrefine || has haze; } && [ -f "$OUTPLY" ]; then
    SEGH=(); [ -d "$DD/seg" ] && SEGH=(--seg-dir "$DD/seg")
    # shellcheck disable=SC2086
    { has haze || has bgrefine || has needles || has clean || needt "$LASTPLY"; } && "$SPY" scripts/object_layers/haze_clean.py --ply "$OUTPLY" --out "$LASTPLY" \
      --dir "$T" --dataset "$DATA" --sim3-json "$P/sim3.json" --cfg-json "$T/config.json" --work "$T/haze" --cloud "$CLOUD" "${SEGH[@]}" ${HZ_ARGS:-} 2>&1 \
      | grep -E "\[haze\] (carve|tune \{)|\[bgref\] glitter|HAZE_CLEAN|Error|Traceback|error" | cut -c1-2000
  fi
  OUTPLY="$LASTPLY"
fi
if has compose || has needles || has clean || has bgrefine || has haze; then
  [ -z "$FRAME" ] || { { has needles || has clean || has bgrefine || has haze || needt "${OUTPLY%.ply}_refaxes.ply"; } && "$CPUPY" scripts/sim3_align_splat.py --colmap-model "$P/dataset/sparse/0" \
    --gt-model "$FRAME" --in-ply "$OUTPLY" --out-ply "${OUTPLY%.ply}_refaxes.ply" | tail -1; }
  ls -la "$OUTPLY"*; md5sum "$OUTPLY" | tee "$T/output.md5"
  # floor-only views behind / above every meshed object, input vs layered background (objects removed in both)
  "$SPY" "$OL" floorviews --dir "$T" --cfg-json "$T/config.json" --sim3-json "$P/sim3.json" --dataset "$DATA" --base-ply "$IN" --ply "$BG" || true
fi
if has meshes && [ -f "$T/scene.glb" ]; then   # mesh delivery: scene.glb + scene.usda + per-object GLBs -> <E>/meshes_<TAG>.tgz
  MT="$E/meshes${TAG:+_$TAG}.tgz"; ( cd "$T" && tar -czhf "$MT" scene.glb $(ls scene.usda 2>/dev/null) $(ls obj*.glb) objects_layers.json )
  bash scripts/deliver.sh "$MT"
fi
has eval || { date; echo OBJ_LAYERS_DONE; exit 0; }

echo "== live SuperSplat checks"
bash env/make_viewer_venv.sh | tail -1
LI="$D/live_in"; L="$T/live"
[ "${FORCE:-0}" = 1 ] && [ -d "$L" ] && mv "$L" "${L}_prev_$(date +%m%d%H%M%S)"
mkdir -p "$LI" "$L" "$L/report"
score() {  # <shots dir with black/ grey/> <tag> <report dir>
  for bg in black grey; do
    [ -f "$3/${2}_$bg.json" ] || "$GPY" scripts/eval_views.py --pred-dir "$1/$bg" --dataset "$TEST" --tag "${2}_$bg" --json-out "$3/${2}_$bg.json" | tail -1
    PYTHONPATH="$PIQ_LIB" "$GPY" - "$1/$bg" "$TEST/images" "$3/${2}_$bg.json" <<'PY'
import json, os, sys, numpy as np, torch, piq
from PIL import Image
pred, gt, js = sys.argv[1:4]; r = json.load(open(js))
if "dists" not in r:
    t = lambda p: torch.from_numpy(np.asarray(Image.open(p).convert("RGB"), np.float32) / 255).permute(2, 0, 1)[None].cuda()
    m = piq.DISTS(reduction="none").cuda(); v = []
    for n in sorted(f for f in os.listdir(pred) if f.endswith(".png") and not f.startswith("_")):
        with torch.no_grad(): v.append(m(t(os.path.join(pred, n)), t(os.path.join(gt, n))).item())
    r["dists"] = round(float(np.mean(v)), 4); json.dump(r, open(js, "w"), indent=2)
print("SCORE", json.dumps({k: r[k] for k in ("tag", "psnr", "ssim", "lpips", "dists") if k in r}))
PY
  done
}
for m in depth radial; do
  [ -f "$LI/onpath_$m/grey/_viewer.json" ] || "$VPY" "${VS[@]}" --bg black grey --sort-mode $m --ply "$IN" --dataset "$TEST" --out-dir "$LI/onpath_$m" | tail -1
  score "$LI/onpath_$m" "in_$m" "$LI"
  [ -f "$L/onpath_$m/grey/_viewer.json" ] || "$VPY" "${VS[@]}" --bg black grey --sort-mode $m --ply "$OUTPLY" --dataset "$TEST" --out-dir "$L/onpath_$m" | tail -1
  score "$L/onpath_$m" "op_$m" "$L/report"
done
"$CPUPY" "$SO" crops --before "$LI/onpath_depth/black" --after "$L/onpath_depth/black" --gt "$TEST/images" --out "$L/onpath_crops.jpg" || true
[ -f "$LI/orbit/_viewer.json" ] || "$VPY" "${VS[@]}" --bg black --ply "$IN" --dataset "$D/orbit" --out-dir "$LI/orbit" | tail -1
[ -f "$L/orbit/_viewer.json" ] || "$VPY" "${VS[@]}" --bg black --ply "$OUTPLY" --dataset "$D/orbit" --out-dir "$L/orbit" | tail -1
"$CPUPY" "$SO" montage --dirs "before=$LI/orbit" "after=$L/orbit" --out-dir "$L/orbit_montage"
CMP="${COMPARE:-}"; [ -n "$CMP" ] && [ -d "$D/$CMP/live/orbit" ] && "$CPUPY" "$SO" montage --dirs "$CMP=$D/$CMP/live/orbit" "layers=$L/orbit" --out-dir "$L/orbit_montage_vs_$CMP" || true
# every DETECTED object (image + LiDAR detections, not only the LiDAR clusters of $D/orbit): orbit at two heights, before |
# [COMPARE's PLY] | after -> $L/orbit_det_montage/o<id>_h*.jpg
if [ "$(get object_layers.eval_det_orbit 0)" = 1 ] && [ -f "$OBJ.json" ]; then
  OD="$D/orbit_$(basename "$OBJ")"
  need "$OD/sparse/0/images.txt" && "$CPUPY" "$SO" orbit --objects "$OBJ" --sim3-json "$P/sim3.json" --dataset "$DATA" --cloud "$CLOUD" --out "$OD" --heights 0.6 1.1 --n-az 6
  [ -f "$LI/orbit_det/_viewer.json" ] || "$VPY" "${VS[@]}" --bg black --ply "$IN" --dataset "$OD" --out-dir "$LI/orbit_det" | tail -1
  [ -f "$L/orbit_det/_viewer.json" ] || "$VPY" "${VS[@]}" --bg black --ply "$OUTPLY" --dataset "$OD" --out-dir "$L/orbit_det" | tail -1
  ODIRS=("before=$LI/orbit_det")
  if [ -n "${COMPARE:-}" ]; then   # COMPARE=v19: that version's layered PLY on the same cameras (rendered once, kept in its live dir)
    CPLY="$E/${NAME}_layers_${COMPARE}.ply"; CL="$D/layers_$COMPARE/live/orbit_det"
    [ -f "$CL/_viewer.json" ] || [ ! -f "$CPLY" ] || "$VPY" "${VS[@]}" --bg black --ply "$CPLY" --dataset "$OD" --out-dir "$CL" | tail -1
    [ -f "$CL/_viewer.json" ] && ODIRS+=("$COMPARE=$CL")
  fi
  ODIRS+=("after=$L/orbit_det")
  "$CPUPY" "$SO" montage --dirs "${ODIRS[@]}" --out-dir "$L/orbit_det_montage" --w 360 || true
fi
if [ -f "$T/bg_refine/bg_eval/sparse/0/images.txt" ]; then   # background-facing views (bg_refine.py, not used for training): before | [COMPARE] | after
  BE="$T/bg_refine/bg_eval"; BDIRS=()
  [ -f "$LI/bg_eval/_viewer.json" ] || "$VPY" "${VS[@]}" --bg black --ply "$IN" --dataset "$BE" --out-dir "$LI/bg_eval" | tail -1; BDIRS+=("before=$LI/bg_eval")
  if [ -n "${COMPARE:-}" ] && [ -f "$E/${NAME}_layers_${COMPARE}.ply" ]; then
    [ -f "$L/bg_eval_$COMPARE/_viewer.json" ] || "$VPY" "${VS[@]}" --bg black --ply "$E/${NAME}_layers_${COMPARE}.ply" --dataset "$BE" --out-dir "$L/bg_eval_$COMPARE" | tail -1
    BDIRS+=("$COMPARE=$L/bg_eval_$COMPARE")
  fi
  [ -f "$L/bg_eval/_viewer.json" ] || "$VPY" "${VS[@]}" --bg black --ply "$OUTPLY" --dataset "$BE" --out-dir "$L/bg_eval" | tail -1; BDIRS+=("after=$L/bg_eval")
  "$CPUPY" "$SO" montage --dirs "${BDIRS[@]}" --out-dir "$L/bg_eval_montage" || true
fi
"$SPY" "$SO" eval --ply "before=$IN" "after=$OUTPLY" --orbit "$D/orbit" --objects "$D/objects" --sim3-json "$P/sim3.json" \
  --cloud "$CLOUD" --live "before=$LI/orbit" "after=$L/orbit" --json-out "$L/proxies.json" | tail -1 || true
INR="${IN%.ply}_refaxes.ply"
if [ -f "$INR" ] && [ -f "${OUTPLY%.ply}_refaxes.ply" ] && [ -f "$RT/sparse/0/images.txt" ]; then
  mi=0; IFS=';' read -ra MV <<< "$MOVES"
  for mv in "${MV[@]}"; do
    [ -f "$LI/offpath$mi/_viewer.json" ] || "$VPY" "${VS[@]}" --bg black --ply "$INR" --dataset "$RT" --every "$EVERY_OFF" --move $mv \
      --out-dir "$LI/offpath$mi" $([ "$mi" = 0 ] && echo --editor) | tail -1 || true
    "$VPY" "${VS[@]}" --bg black --ply "${OUTPLY%.ply}_refaxes.ply" --dataset "$RT" --every "$EVERY_OFF" --move $mv \
      --out-dir "$L/offpath$mi" $([ "$mi" = 0 ] && echo --editor) | tail -1 || true
    "$CPUPY" "$SO" montage --dirs "before=$LI/offpath$mi" "after=$L/offpath$mi" --out-dir "$L/offpath${mi}_montage" || true
    mi=$((mi + 1))
  done
fi
"$CPUPY" - "$L" "$LI" "$T" <<'PY'
import json, os, sys
L, LI, T = sys.argv[1:4]; r = {}
for m in ("depth", "radial"):
    for bg in ("black", "grey"):
        for tag, d in (("in", LI), ("op", os.path.join(L, "report"))):
            f = os.path.join(d, f"{tag}_{m}_{bg}.json")
            if os.path.exists(f):
                j = json.load(open(f)); r[f"{tag}_{m}_{bg}"] = {k: j.get(k) for k in ("psnr", "ssim", "lpips", "dists")}
p = os.path.join(L, "proxies.json")
if os.path.exists(p):
    j = json.load(open(p)); r["orbit"] = {k: {"spike": v["spike_frac_object_zone"], "needle": v["needle_frac_object_zone"], **v["summary"]} for k, v in j.items()}
f = os.path.join(T, "objects_layers.json")
if os.path.exists(f):
    j = json.load(open(f)); r["objects"] = {k: v.get("decision") for k, v in j["objects"].items()}; r["vlm_cost"] = j.get("vlm_cost")
json.dump(r, open(os.path.join(L, "summary.json"), "w"), indent=1); print("OBJ_LAYERS_SUMMARY", json.dumps(r))
PY
date; echo OBJ_LAYERS_DONE
