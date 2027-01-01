#!/bin/bash
# F11 (01-01): the release changed to F10-8b-lr1e4-s3 (pre-registered rule). Rebuilds the demo's model from runs/slm/public:
# merged 8B (HF) -> OpenVINO 8-bit, checks it against the release (§41 bar: BPC within 1e-3 of torch), then restarts the demo.
# The old merged folders are kept as *_A4-top2-s3. CPU only, 8 threads. Run from the repository root.
set -e
M=runs/slm/merged; OLD=A4-top2-s3
[ -d $M/8B-hf_$OLD ] || mv $M/8B-hf $M/8B-hf_$OLD
OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES= .venv-dh/bin/python scripts/slm_compile.py save --model 8B
[ -d $M/8B-ov-int8_$OLD ] || mv $M/8B-ov-int8 $M/8B-ov-int8_$OLD
OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES= .venv-ov/bin/python scripts/slm_runtime.py run --model 8B --only ov-int8
cp runs/slm/public/card.json $M/8B-ov-int8/card.json
grep -q '"source_run": "F10-8b-lr1e4-s3"' $M/8B-ov-int8/card.json
pkill -f "ddakjibon_slm.web --runtime openvino" || true      # the demo this session started; ensure_djb.sh brings it back within 5 minutes
sleep 20; bash scripts/ensure_djb.sh || true
echo swapped
