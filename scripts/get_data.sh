#!/usr/bin/env bash
# Download the DeepWeeds labels and photos (CC BY 4.0, 468 MB) from the authors' links.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw
python=${PYTHON:-.venv/bin/python}
if [ ! -s data/raw/labels.csv ]; then
  curl -fL --retry 3 -o data/raw/labels.csv \
    https://raw.githubusercontent.com/AlexOlsen/DeepWeeds/master/labels/labels.csv
fi
if [ ! -d data/raw/images ]; then
  [ -s data/raw/images.zip ] || "$python" -m gdown 1xnK3B6K6KekDI55vwJ0vnc2IGoDga9cj -O data/raw/images.zip
  rm -rf data/raw/unpacked && mkdir data/raw/unpacked
  unzip -q data/raw/images.zip -d data/raw/unpacked
  first=$(find data/raw/unpacked -name '*.jpg' -print -quit)
  mv "$(dirname "$first")" data/raw/images
  rm -rf data/raw/unpacked
fi
found=$(find data/raw/images -name '*.jpg' | wc -l | tr -d ' ')
[ "$found" = 17509 ] || { echo "expected 17509 photos, found $found" >&2; exit 1; }
echo "17,509 photos ready in data/raw/images"
