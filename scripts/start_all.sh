#!/bin/bash
# ================================
# Start Voice AI Agent
# ================================
echo "Activating conda environment..."
source ~/anaconda3/etc/profile.d/conda.sh
conda activate voice-agent

echo "Starting Voice AI Agent server..."
cd "$(dirname "$0")/.."
python server.py