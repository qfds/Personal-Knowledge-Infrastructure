#!/bin/sh
PY=python3
cd $KB_PARENT
export PYTHONIOENCODING=utf-8
"$PY" .tmptemp/reindex.py
