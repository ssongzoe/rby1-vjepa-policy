#!/usr/bin/env bash
set -euo pipefail

ROOT="$HOME/project/vjepa"

source "$ROOT/.venv/bin/activate"
cd "$ROOT/VJEPA-Policy"

export WANDB_MODE=disabled

python -u scripts/train_vjepa_policy.py \
    --dataset-dirs "$HOME/project/dataset/bobbin_all_5" \
    --text-cache-dir "$ROOT/cache/rby1_t5" \
    --dataset-stats "$ROOT/configs/rby1_dataset_stats.json" \
    --output-dir "$ROOT/outputs/rby1_droid_aug_smoke" \
    --views \
        observation.images.front \
        observation.images.left \
        observation.images.right \
    --view-layout independent \
    --instruction-override "Pick up the six bobbins from the cart one by one in a fixed sequence, and place each bobbin into its designated slot on the rack." \
    --augmentation rby1 \
 --resize-mode letterbox \
    --checkpoint "$ROOT/pretrained/encoders/vjepa2_1_vitl.pt" \
    --encoder vjepa2_1_vitl \
    --encoder-checkpoint-key ema_encoder \
    --predictor-init "$ROOT/pretrained/checkpoints/droid/predictor_pretraining/checkpoint_step100000.pt" \
    --predictor-view-map 0 1 1 \
    --crop-size 256 \
    --patch-size 16 \
    --tubelet-size 2 \
    --num-frames 49 \
    --past-frames 6 \
    --video-frame-stride 6 \
    --video-backend pyav \
    --require-full-future-window \
    --action-normalization QUANTILE \
    --state-normalization QUANTILE \
    --no-clip-normalized \
    --context-tubelets 1 \
    --pred-depth 24 \
    --pred-embed-dim 1024 \
    --pred-num-heads 16 \
    --predictor-rope-frequency-pairing corrected \
    --encoder-interpolate-rope \
    --lang-dim 4096 \
    --context-len 129 \
    --proprio-dim 24 \
    --max-state-dim 48 \
    --proprio-encoding identity \
    --action-dim 31 \
    --action-chunk-size 48 \
    --action-hidden-size 512 \
    --action-num-layers 24 \
    --condition-num-heads 8 \
    --action-loss-weight 1.0 \
    --action-num-inference-steps 10 \
    --batch-size 1 \
    --num-workers 0 \
    --gradient-accumulation-steps 1 \
    --mixed-precision bf16 \
    --use-activation-checkpointing \
    --activation-checkpointing-blocks 24 \
    --lr 1e-4 \
    --max-steps 10 \
    --num-epochs 1 \
    --seed 7 \
    --log-every 1 \
    --save-every 10
