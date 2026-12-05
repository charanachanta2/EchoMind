#!/usr/bin/env sh
cd "$(dirname "$0")"
python3 -c "import sklearn" 2>/dev/null || pip install -r requirements.txt
python3 app.py
