#!/bin/sh
# Run Windows Python via WSL interop so 127.0.0.1:5432 resolves to container ports.
PY=python3
cd $KB_PARENT
export PYTHONIOENCODING=utf-8
"$PY" -c "
import sys, json
sys.path.insert(0,'knowbase/backend')
from app.ingest import Ingestor
ing = Ingestor()
res = ing.ingest_directory('D:/Archive')
print(json.dumps(res, ensure_ascii=False, indent=2))
"
