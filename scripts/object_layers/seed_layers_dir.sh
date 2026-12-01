#!/bin/bash
# Seed a new layers work dir from an earlier run (same detection) so object_layers.sbatch redoes only the stages asked for:
#   bash scripts/object_layers/seed_layers_dir.sh <src layers dir> <new layers dir>
# COPIED (later stages write into them; the source is never modified): ev/, vlm_in/, evidence.json, vlm/recipe_obj*.json.
# SYMLINKED (read only): floor completion (floor_*.ply / floor_map*.npz / floor_filled_floorfill.json), training-weight stats.
set -euo pipefail
S="$1"; T="$2"; mkdir -p "$T/vlm"
[ -e "$T/ev" ] || cp -r "$S/ev" "$T/ev"
[ -e "$T/vlm_in" ] || cp -r "$S/vlm_in" "$T/vlm_in"
[ -e "$T/evidence.json" ] || cp "$S/evidence.json" "$T/evidence.json"
for f in "$S"/vlm/recipe_obj*.json; do [ -e "$T/vlm/$(basename "$f")" ] || cp "$f" "$T/vlm/"; done
for f in floor_base.ply floor_filled.ply floor_filled_floorfill.json floor_map.npz floor_map_inpainted.npz train_w_bg.npz train_w_in.npz; do
  [ -e "$T/$f" ] || [ ! -e "$S/$f" ] || ln -s "$(readlink -f "$S/$f")" "$T/$f"
done
ls -la "$T" | head -30
