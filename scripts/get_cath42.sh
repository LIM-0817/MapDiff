#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
raw=data/cath42/raw
mkdir -p "$raw"
get_file() {
    if [ ! -s "$raw/$2" ]; then
        curl -fSL --retry 3 "https://people.csail.mit.edu/ingraham/graph-protein-design/data/cath/$1" -o "$raw/$2.part"
        mv "$raw/$2.part" "$raw/$2"
    fi
}
get_file chain_set.jsonl chain_set.jsonl
get_file chain_set_splits.json mit_splits.json
cp data/source/chain_set_splits_cath_4_2.json "$raw/"
python scripts/prepare_cath42.py
