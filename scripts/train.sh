#!/usr/bin/env bash
set -euo pipefail
python -m src.data_gen
python -m src.preprocess
python -m src.train