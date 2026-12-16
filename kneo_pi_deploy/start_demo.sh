#!/usr/bin/env bash
set -e

PID_FILE="$HOME/parking_ai/live_demo.pid"
if [ -f "$PID_FILE" ]; then
    OLD_PID=$(cat "$PID_FILE" 2>/dev/null || true)
    if [ -n "$OLD_PID" ] && kill -0 "$OLD_PID" 2>/dev/null; then
        kill "$OLD_PID" 2>/dev/null || true
        sleep 1
    fi
fi

IP=$(ip -4 addr show | awk '/inet / && !/127.0.0.1/ {print $2}' | cut -d/ -f1 | head -n1)
echo "======================================================"
echo "  KNEO Pi (KL730 NPU) AI Parking Live Demo"
echo "  Open in browser: http://${IP:-192.168.0.209}:8080"
echo "======================================================"

if [ "${1:-}" = "--bg" ]; then
    setsid python3 "$HOME/parking_ai/kneo_pi_deploy/kneo_pi_live_demo.py" --port 8080 \
        > "$HOME/parking_ai/live_demo.log" 2>&1 < /dev/null &
    NEW_PID=$!
    echo "$NEW_PID" > "$PID_FILE"
    echo "Started in background (PID=$NEW_PID), log: ~/parking_ai/live_demo.log"
else
    echo $$ > "$PID_FILE"
    exec python3 "$HOME/parking_ai/kneo_pi_deploy/kneo_pi_live_demo.py" --port 8080 "$@"
fi
