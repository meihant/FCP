#!/bin/bash
# Submit through the public Python driver, which records exact afterok dependencies.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
exec python3.11 -B "$HERE/submit_jobs.py" --plan "$1"
