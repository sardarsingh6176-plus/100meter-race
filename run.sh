#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

MODE="${1:-check}"
PY=".venv/bin/python"
[[ -x "$PY" ]] || PY="python"

require_file() {
    local path="$1"
    local label="${2:-file}"
    if [[ ! -s "$path" ]]; then
        echo "ERROR: Missing or empty $label: $path" >&2
        exit 1
    fi
}

case "$MODE" in
    check)
        "$PY" -c "import mujoco, gymnasium, stable_baselines3, torch, numpy, imageio, cv2, config; config.ensure_dirs(); print('OK:', config.PROJECT_ROOT, config.get_device())"
        ;;
    tracks)
        "$PY" track_builder.py
        ;;
    train-mine)
        for s in stage1_flat stage2a_slopes_turns stage2b_hurdles stage2b_h08 stage2b_h14 stage2b_h22 stage3_gauntlet; do
            require_file "assets/${s}.xml" "track XML"
        done
        "$PY" train_mine.py
        ;;
    train-llms)
        for s in stage1_flat stage2a_slopes_turns stage2b_hurdles stage2b_h08 stage2b_h14 stage2b_h22 stage3_gauntlet; do
            require_file "assets/${s}.xml" "track XML"
        done
        "$PY" train_llms.py
        ;;
    race)
        require_file "assets/race_arena.xml" "race arena XML"
        for m in mine llm1 llm2 llm3; do
            require_file "models/${m}_stage3_gauntlet.zip" "$m model"
            require_file "models/${m}_stage3_gauntlet_vecnorm.pkl" "$m vecnorm"
        done
        "$PY" creata_race.py
        ;;
    smoke-test)
        for s in stage1_flat stage2a_slopes_turns stage2b_hurdles stage2b_h08 stage2b_h14 stage2b_h22 stage3_gauntlet race_arena; do
            require_file "assets/${s}.xml" "track XML"
        done
        "$PY" train_mine.py --smoke-test --run-name _smoke
        "$PY" creata_race.py --smoke-test --smoke-model _smoke
        require_file "videos/smoke_test.mp4" "5-second smoke test MP4"
        rm -f models/_smoke_* replays/_smoke_*.npz
        rm -rf logs/_smoke
        echo "SMOKE TEST PASSED: videos/smoke_test.mp4"
        ;;
    *)
        echo "Usage: ./run.sh {check|tracks|train-mine|train-llms|race|smoke-test}" >&2
        exit 1
        ;;
esac