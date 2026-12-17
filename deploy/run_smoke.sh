#!/bin/sh
PY=python3
cd /path/to/KnowBase
export PYTHONIOENCODING=utf-8
"$PY" knowbase/tests/test_api_smoke.py
