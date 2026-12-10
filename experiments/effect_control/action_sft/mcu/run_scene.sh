#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 3 ]]; then
    echo 'Usage from benchmark checkout: bash "$KIT/run_scene.sh" SCENE_ID gamescaling|gamescaling-base NEW_OUTPUT_DIR' >&2
    exit 2
fi
: "${MCU_GS_PYTHON:?Set this to the absolute model-environment Python path}"
: "${MCU_ARCHIVE:?Set this to the directory containing manifest/ and scenes/}"
kit=$(cd "$(dirname "$0")" && pwd)
scene=$1
model=$2
output=$3
if [[ "$model" != gamescaling && "$model" != gamescaling-base ]]; then
    echo 'Choose gamescaling for LoRA or gamescaling-base for the original weights.' >&2
    exit 2
fi
for file in "$MCU_ARCHIVE/manifest/$scene.json" "$MCU_ARCHIVE/scenes/$scene/scene.json" "$MCU_ARCHIVE/scenes/$scene/base-world.zip"; do
    if [[ ! -s "$file" ]]; then
        echo "Missing archived scene asset: $file" >&2
        exit 1
    fi
done
export PYTHONPATH="$kit${PYTHONPATH:+:$PYTHONPATH}"
exec python -m experiments.effect_control.replication.mcu_subset \
    --scene-file "$MCU_ARCHIVE/manifest/$scene.json" --scene-dir "$MCU_ARCHIVE/scenes/$scene" \
    --model "$model" --output "$output"
