#!/bin/bash
# Full-parameter SFT of Qwen3.5-9B on the r5 corpus with ms-swift -- the recipe of a2 (img10-9b, checkpoint-306).
#
# Loss only on the final assistant turn (each sample = one step, earlier steps are weight-0 context).
# 6,474 rows at global batch 64 -> 102 steps / epoch, 306 steps for 3 epochs; the released a2 is the epoch-3 endpoint.
# Global batch = NNODES x NPROC_PER_NODE x 1 x accumulation; a2 ran 8 GPUs x accum 8. Same global batch with another
# split gives the same gradient (swift averages the loss over supervised tokens of the whole global batch).
# The image window (10 screenshots) is fixed when the corpus is built, not here. IMAGE_MAX_TOKEN_NUM=2048 keeps a
# 1920x1088 screenshot at its rollout resolution (2,040 visual tokens).
#
# --preserve_thinking true keeps the earlier steps' <think> in the encoded context, as the rollout and evaluation do.
# Values match a2's saved args.json (ms-swift 4.5.0.dev0); a2 additionally logged every 2 steps and had
# --enable_channel_loss on, which only adds per-channel loss logging and does not change the gradient.
#
# Required env: MODEL (Qwen3.5-9B checkpoint), DATA (train_swift.jsonl), OUT.
# Optional: NNODES / NODE_RANK / MASTER_ADDR / MASTER_PORT / NPROC_PER_NODE (default 1 node x 8 GPUs), REPORT=wandb.
# usage: MODEL=Qwen/Qwen3.5-9B DATA=data/r5/train_swift.jsonl OUT=out/a2 bash train_sft.sh
set -euo pipefail
: "${MODEL:?}" "${DATA:?}" "${OUT:?}"
GB=64
export NNODES=${NNODES:-1} NODE_RANK=${NODE_RANK:-0} NPROC_PER_NODE=${NPROC_PER_NODE:-8}
export MASTER_ADDR=${MASTER_ADDR:-127.0.0.1} MASTER_PORT=${MASTER_PORT:-29500}
export IMAGE_MAX_TOKEN_NUM=2048 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
GPUS=$((NNODES * NPROC_PER_NODE))
GA=$((GB / GPUS))
[[ $((GA * GPUS)) == "$GB" ]] || { echo "NNODES x NPROC_PER_NODE must divide $GB" >&2; exit 1; }
swift sft \
  --model "$MODEL" --model_type qwen3_5 --template qwen3_5 \
  --dataset "$DATA" --split_dataset_ratio 0 --tuner_type full --loss_scale last_round \
  --preserve_thinking true \
  --freeze_vit true --freeze_aligner true \
  --torch_dtype bfloat16 --attn_impl sdpa --deepspeed zero2_offload --gradient_checkpointing true \
  --learning_rate 3e-6 --lr_scheduler_type cosine --warmup_ratio 0.1 --num_train_epochs 3 \
  --per_device_train_batch_size 1 --gradient_accumulation_steps "$GA" \
  --weight_decay 0.0 --adam_beta2 0.999 --max_grad_norm 1.0 \
  --max_length 65536 --truncation_strategy delete \
  --seed 42 --data_seed 42 \
  --save_strategy steps --save_steps 34 --save_total_limit 10 \
  --logging_steps 1 --report_to "${REPORT:-none}" --output_dir "$OUT"
