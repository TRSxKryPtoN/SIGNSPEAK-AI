#!/usr/bin/env bash
# Start the API (port 5000) and the dashboard (port 8501) together.
set -e
cd "$(dirname "$0")"
python backend/app.py &
API_PID=$!
trap 'kill $API_PID 2>/dev/null' EXIT
streamlit run dashboard/dashboard.py --server.port 8501
