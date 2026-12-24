#!/bin/sh
# Run the retrieval regression suite via WSL Python interop.
PY=python3
cd $KB_PARENT
export PYTHONIOENCODING=utf-8
"$PY" knowbase/tests/eval_retrieval.py
