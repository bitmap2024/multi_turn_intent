#!/bin/bash
set -e
cd "$(dirname "$0")"

# SaaS LLM 配置（按需修改或在外部 export）
export LLM_API_KEY="${LLM_API_KEY:}"
export LLM_BASE_URL="${LLM_BASE_URL:-https://api.deepseek.com}"
export LLM_MODEL="${LLM_MODEL:-deepseek-v4-pro}"
# export LLM_API_KEY="${LLM_API_KEY:-}"
# export LLM_BASE_URL="${LLM_BASE_URL:-https://ark.cn-beijing.volces.com/api/v3}"
# export LLM_MODEL="${LLM_MODEL:-doubao-seed-2-0-pro-260215}"
# 小批量先验证流程；确认质量后调大 --per-intent
python gen_data.py \
  --out data/raw5.jsonl \
  --per-intent 20 \
  --batch-size 10 \
  --max-history-turns 20 \
  --workers 10
