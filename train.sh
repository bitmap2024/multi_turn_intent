#!/bin/bash
set -e
cd "$(dirname "$0")"

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

output_dir="/root/code/multi_turn_intent/checkpoints"
mkdir -p $output_dir
echo "output_dir: $output_dir"

train_file="data/train/train.jsonl"
val_file="data/train/eval.jsonl"
echo "train_file: $train_file"
echo "val_file: $val_file"


python train.py \
  --model_name_or_path /root/autodl-tmp/hf_models/Qwen2.5-0.5B-Instruct \
  --train_file $train_data_file \
  --val_file $val_data_file \
  --output_dir $output_dir \
  --max_length 512 \
  --batch_size 16 \
  --eval_batch_size 32 \
  --lr 2e-5 \
  --epochs 5 \
  --val_ratio 0.1 \
  --save_steps 100 \
  --bf16
