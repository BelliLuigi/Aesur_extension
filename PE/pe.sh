#!/bin/bash
# HTCondor GPU entrypoint for batched PE runs (mirrors repo train.sh)
set -e
mkdir -p PE/condor_logs PE/out
uv run python -u PE/run_pe.py "$@"
