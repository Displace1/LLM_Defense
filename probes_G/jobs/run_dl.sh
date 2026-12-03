#!/bin/bash
# Launch the multi-range downloader detached from the SSH session.
set -u
PY=/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/cwd-tradeoff/bin/python
DEST=/hpc2ssd/JH_DATA/spooler/dsaa2012_065/hf/models/Qwen3.5-4B-text
PROJ="$HOME/DSAA2012/probes_G"

# stop the old watcher so it does not submit jobs against an incomplete cache
for pid in $(pgrep -u "$USER" -f "watch_then_run.sh" 2>/dev/null); do
  kill "$pid" 2>/dev/null && echo "watch stopped ($pid)"
done

# stop any stale downloader
for pid in $(pgrep -u "$USER" -f "dl_text_only.py|dl_qwen.py" 2>/dev/null); do
  kill "$pid" 2>/dev/null && echo "download stopped ($pid)"
done

cd "$PROJ" || exit 1
export SEG_PER_FILE="${SEG_PER_FILE:-8}"
export DL_SOURCE="${DL_SOURCE:-modelscope}"
nohup "$PY" code/dl_text_only.py "$DEST" > "$HOME/dl_text.log" 2>&1 < /dev/null &
sleep 6
echo "launched pid=$(pgrep -u "$USER" -f dl_text_only.py | head -1) source=$DL_SOURCE segs=$SEG_PER_FILE"
echo "--- log head ---"
head -12 "$HOME/dl_text.log" 2>/dev/null
