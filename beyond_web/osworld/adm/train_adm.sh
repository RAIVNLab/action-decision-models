#!/bin/bash
# Train the selection ADM (ADM) or a Bradley-Terry scalar RM with ms-swift, initialised from the SFT actor (a2).
# Recipe adapted from the web ADM LoRA and scalar-RM recipes; vision tower and aligner
# frozen; screenshots at the actor's own resolution (IMAGE_MAX_TOKEN_NUM 2048).
#   MODE=sel  swift sft: loss on the selection turn ({"selection": N}, with the teacher's reason in the think block when the
#             data was built with build_adm_data.py --cot)
#   MODE=bt   swift rlhf --rlhf_type rm: value head, -logsigmoid(r_chosen - r_rejected); lr 5e-5, 1 epoch
#   TUNER=full (MODE=sel; the released ADM): the actor's own SFT recipe -- full-parameter, lr 3e-6, warmup 0.1, 3 epochs,
#             global batch 64, adam_beta2 0.999, DeepSpeed zero2_offload; the last checkpoint is the model.
#   TUNER=lora: LoRA r32 / alpha 64 / dropout 0.05 on all linear layers, global batch 16, lr 1e-4, 2 epochs; merged afterwards.
# Global batch is fixed per tuner whatever the GPU count (accumulation = GB / GPUs).
# Required env: MODE, DATA (build_adm_data.py --out dir), NAME, ACTOR (the SFT actor checkpoint), OUT_ROOT.
# Optional: NNODES / NODE_RANK / MASTER_ADDR / MASTER_PORT / NPROC_PER_NODE (default 1 node x 8 GPUs),
#   RESUME=<checkpoint dir>, MAX_STEPS=N EVERY=M (smoke run; save + eval every M steps, default 250), REPORT=wandb.
# usage: MODE=sel TUNER=full DATA=data/adm NAME=adm ACTOR=ckpt/a2 OUT_ROOT=out bash adm/train_adm.sh
set -euo pipefail
umask 077
: "${MODE:?}" "${DATA:?}" "${NAME:?}" "${ACTOR:?}" "${OUT_ROOT:?}"
OUT=$OUT_ROOT/$NAME
CODE=$(cd "$(dirname "$0")/.." && pwd)
NODE_RANK=${NODE_RANK:-0}
[[ $NODE_RANK != 0 || ! -e "$OUT" ]] || { echo "Refusing to overwrite $OUT" >&2; exit 1; }
if [[ $NODE_RANK == 0 ]]; then
  mkdir -p "$OUT"
  sha256sum "$DATA/${MODE}_train.jsonl" "$DATA/${MODE}_val.jsonl" > "$OUT/DATA.sha256"
  git -C "$CODE" rev-parse HEAD > "$OUT/CODE_COMMIT" 2>/dev/null || true
fi
export NCCL_P2P_DISABLE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export IMAGE_MAX_TOKEN_NUM=2048
export NNODES=${NNODES:-1} NODE_RANK NPROC_PER_NODE=${NPROC_PER_NODE:-8}
export MASTER_ADDR=${MASTER_ADDR:-127.0.0.1} MASTER_PORT=${MASTER_PORT:-$((20000 + RANDOM % 9000))}
GPUS=$((NNODES * NPROC_PER_NODE))
TUNER=${TUNER:-lora}
case $TUNER in
  lora) GB=16 LR=1e-4 EPOCHS=2
        TUNE=(--tuner_type lora --lora_rank 32 --lora_alpha 64 --lora_dropout 0.05 --target_modules all-linear --warmup_ratio 0.05) ;;
  full) GB=64 LR=3e-6 EPOCHS=3
        TUNE=(--tuner_type full --deepspeed zero2_offload --adam_beta2 0.999 --warmup_ratio 0.1) ;;
  *) echo "TUNER must be lora or full" >&2; exit 1 ;;
esac
GA=$((GB / GPUS))  # the global batch stays GB whatever the GPU count
[[ $((GA * GPUS)) == $GB ]] || { echo "NNODES x NPROC_PER_NODE must divide $GB" >&2; exit 1; }
REPORT=${REPORT:-none}
ARGS=(--model "$ACTOR" --model_type qwen3_5 --template qwen3_5
  --dataset "$DATA/${MODE}_train.jsonl" --val_dataset "$DATA/${MODE}_val.jsonl"
  "${TUNE[@]}"
  --freeze_vit true --freeze_aligner true --attn_impl sdpa --torch_dtype bfloat16
  --per_device_train_batch_size 1 --per_device_eval_batch_size 1 --gradient_accumulation_steps "$GA"
  --lr_scheduler_type cosine --weight_decay 0.0
  --seed 42 --data_seed 42 --max_length 32768 --gradient_checkpointing true
  --save_strategy steps --save_steps "${EVERY:-250}" --save_total_limit 4 --eval_strategy steps --eval_steps "${EVERY:-250}"
  --logging_steps 1 --report_to "$REPORT" --run_name "$NAME" --output_dir "$OUT"
  ${MAX_STEPS:+--max_steps "$MAX_STEPS"} ${RESUME:+--resume_from_checkpoint "$RESUME"})
echo "MODE=$MODE TUNER=$TUNER NAME=$NAME nodes=$NNODES rank=$NODE_RANK gpus=$GPUS accum=$GA gb=$GB lr=$LR epochs=$EPOCHS node=$(hostname) data=$DATA rows=$(wc -l < "$DATA/${MODE}_train.jsonl")"
case $MODE in
  sel) swift sft "${ARGS[@]}" --learning_rate "$LR" --num_train_epochs "$EPOCHS" ;;
  bt) swift rlhf --rlhf_type rm "${ARGS[@]}" --learning_rate 5e-5 --num_train_epochs 1 ;;
  *) echo "MODE must be sel or bt" >&2; exit 1 ;;
esac
if [[ $MODE == sel && $TUNER == lora && -z "${MAX_STEPS:-}" && $NODE_RANK == 0 ]]; then
  CKPT=$(ls -d "$OUT"/v*/checkpoint-* | sort -V | tail -1)
  swift export --adapters "$CKPT" --merge_lora true --output_dir "$OUT/merged"
  [[ -s "$OUT/merged/config.json" ]] || { echo "merge failed"; exit 1; }
fi
echo "Completed $NAME"
