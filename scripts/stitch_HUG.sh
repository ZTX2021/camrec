#!/usr/bin/env bash
# Assemble per-task recordings into a single mp4 per task.
#
# For each unique task name under RECORDINGS_DIR:
#   - Pick the task_dir with the latest timestamp.
#   - If record.mp4 exists (continuous mode): cp to ASSEMBLE_DIR/<task>.mp4
#   - If record_NNN.mp4 exist (separate mode): python -m camrec.stitch → ASSEMBLE_DIR/<task>.mp4
#   - If both exist: skip with warning.
#   - If output already exists in ASSEMBLE_DIR: skip with notice (idempotent).

set -euo pipefail

RECORDINGS_DIR=/home/grail/recordings
ASSEMBLE_DIR=$RECORDINGS_DIR/Assemble
CONDA_ENV=camrec

# ── helpers ──────────────────────────────────────────────────────────────────

info()  { echo "[stitch_HUG] $*"; }
warn()  { echo "[stitch_HUG] WARNING: $*" >&2; }
skip()  { echo "[stitch_HUG] SKIP: $*"; }

# ── collect task dirs ─────────────────────────────────────────────────────────
# Directories must match <task>_YYYYMMDD-HHMMSS (8 digits, dash, 6 digits).

declare -A LATEST_DIR   # task_name → latest task_dir path
declare -A LATEST_TS    # task_name → latest timestamp string

for dir in "$RECORDINGS_DIR"/*/; do
    [[ -d "$dir" ]] || continue
    basename=$(basename "$dir")
    # Match trailing _YYYYMMDD-HHMMSS
    if [[ "$basename" =~ ^(.+)_([0-9]{8}-[0-9]{6})$ ]]; then
        task="${BASH_REMATCH[1]}"
        ts="${BASH_REMATCH[2]}"
        # Keep the entry with the lexicographically largest timestamp
        if [[ -z "${LATEST_TS[$task]:-}" || "$ts" > "${LATEST_TS[$task]}" ]]; then
            LATEST_DIR[$task]="$dir"
            LATEST_TS[$task]="$ts"
        fi
    fi
done

if [[ ${#LATEST_DIR[@]} -eq 0 ]]; then
    info "No task directories found under $RECORDINGS_DIR — nothing to do."
    exit 0
fi

mkdir -p "$ASSEMBLE_DIR"
info "Found ${#LATEST_DIR[@]} task(s). Output → $ASSEMBLE_DIR"
echo ""

# ── process each task ─────────────────────────────────────────────────────────

for task in $(echo "${!LATEST_DIR[@]}" | tr ' ' '\n' | sort); do
    dir="${LATEST_DIR[$task]}"
    out="$ASSEMBLE_DIR/${task}.mp4"

    info "──────────────────────────────────────────"
    info "Task : $task"
    info "Dir  : $dir  (ts=${LATEST_TS[$task]})"
    info "Out  : $out"

    # Idempotency check
    if [[ -f "$out" ]]; then
        skip "$out already exists — skipping."
        echo ""
        continue
    fi

    has_continuous=false
    has_separate=false
    [[ -f "${dir}record.mp4" ]] && has_continuous=true
    # Check for at least one record_NNN.mp4
    for f in "${dir}"record_[0-9]*.mp4; do
        [[ -f "$f" ]] && has_separate=true && break
    done

    if $has_continuous && $has_separate; then
        warn "Task '$task': both record.mp4 and record_NNN.mp4 found in $dir — skipping."
        echo ""
        continue
    fi

    if $has_continuous; then
        info "Mode : continuous (cp)"
        cp "${dir}record.mp4" "$out"
        info "Done : $out"

    elif $has_separate; then
        info "Mode : separate (stitch)"
        conda run -n "$CONDA_ENV" python -m camrec.stitch "$dir" --out "$out"
        info "Done : $out"

    else
        warn "Task '$task': no record.mp4 or record_NNN.mp4 found in $dir — skipping."
    fi

    echo ""
done

info "All tasks processed."
