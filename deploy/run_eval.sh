#!/bin/sh
# Run the retrieval regression suite via WSL Python interop.
PY=python3
cd /path/to/KnowBase
export PYTHONIOENCODING=utf-8
"$PY" knowbase/tests/eval_retrieval.py
