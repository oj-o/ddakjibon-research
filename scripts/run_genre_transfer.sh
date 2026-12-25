#!/usr/bin/env bash
# Full pipeline. Completed pretraining runs and folds are skipped on restart.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f data/transfer/manifest.json ] || python scripts/prepare_transfer_corpus.py
python scripts/genre_transfer.py ngram &
ngram=$!
for seed in 1 2 3; do
  python scripts/genre_transfer.py pretrain --seed "$seed"
  python scripts/genre_transfer.py adapt --seed "$seed"
  python scripts/genre_transfer.py scratch --seed "$seed"
done
wait "$ngram"
python scripts/analyze_genre_transfer.py
