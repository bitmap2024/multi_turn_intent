# 多轮对话意图识别 (Qwen2.5-0.5B-Instruct 编码器 + 分类头)

用 `Qwen/Qwen2.5-0.5B-Instruct` 作编码器，后接一个线性分类头，对**多轮对话**中
“当前用户输入”的真实意图做分类。

## 意图标签 (13 类)

`chat, flirt, sex, clench-penis, volume-up, volume-down, standby, shutdown, bettery, cosplay, profile, soothe_sleep, no-semantic`

标签顺序定义在 `intents.py`，是全流程 `id2label` 的唯一真源，请勿随意调整。

## 数据格式

每条样本 (jsonl 一行) 是一条**完整多轮对话**，只有一个 `messages` 数组：

```json
{
  "messages": [
    {"role": "user", "content": "我回来了", "label": "chat"},
    {"role": "ai",   "content": "欢迎回来亲爱的..."},
    {"role": "user", "content": "先待着别说话，我专心看会儿书", "label": "standby"}
  ]
}
```

约束（不满足的对话会被直接丢弃）：

- `role` 只有 `user` 和 `ai`；
- **必须 user 开头、user/ai 严格交替、user 结尾**；
- **每个 user 都带 `label`**（`ai` 不带）。

训练时会自动**按 user 轮次展开**为多条样本，不浪费中间轮次。
也可用 `python expand_data.py --in data/raw5.jsonl --out data/expanded.jsonl` 查看展开结果。


## 目录结构

| 文件 | 作用 |
| --- | --- |
| `intents.py` | 标签、描述、固定 system prompt |
| `prompt_utils.py` | 把 (system, history, current_user) 套 chat template，训练/推理共用 |
| `gen_data.py` / `gen_data.sh` | **Step1** 调 SaaS LLM 生成语料 |
| `dataset.py` | 数据加载、编码、分层划分 train/val |
| `train.py` / `train.sh` | **Step2** HuggingFace Trainer 训练 + 导出 |
| `infer_torch.py` | torch 推理（加载完整分类模型，用于对拍验证） |
| `infer_vllm.py` | 生产推理：vLLM 提 hidden + torch 分类头 |
| `eval.py` | 验证集评估：每类 P/R/F1 + 混淆矩阵 |

## Step1: 生成语料

```bash
export LLM_API_KEY=sk-xxx
export LLM_BASE_URL=https://api.openai.com/v1   # 或你的 SaaS 兼容地址
export LLM_MODEL=gpt-4o-mini
bash gen_data.sh
```

默认每个意图只生成 40 条（小批量先验证流程，**不是全量**），确认质量后调大
`--per-intent`。输出在 `data/raw.jsonl`。

## Step2: 训练

```bash
bash train.sh
```

训练结束自动导出到 `outputs/`：

- `outputs/`：完整 `Qwen2ForSequenceClassification` 模型（torch 推理用）
- `outputs/backbone/`：纯 Qwen2 主干（给 vLLM 加载）
- `outputs/classifier_head.pt`：分类头权重 + `id2label`
- `outputs/labels.json`

## 推理

torch（验证）:

```bash
python infer_torch.py --model_dir outputs --text "那火山爆发会怎么样？"
```

vLLM（生产，LLM 主干用 vLLM，分类头用 torch）:

```bash
python infer_vllm.py --backbone_dir outputs/backbone --head_path outputs/classifier_head.pt
```

## 评估

复现训练时的验证集划分（相同 seed/val_ratio）并评估：

```bash
python eval.py --model_dir outputs --data_file data/raw.jsonl --val_ratio 0.1
```

或指定独立测试文件：

```bash
python eval.py --model_dir outputs --eval_file data/test.jsonl
```

输出每类 precision/recall/F1、accuracy、macro/weighted 平均，以及混淆矩阵。

## 设计要点

- **编码器 + 分类头**：直接用 `Qwen2ForSequenceClassification`，其结构就是
  `Qwen2Model` 主干 + `score` 线性头，取**最后一个非 pad token** 的最终层 hidden state
  做分类。
- **为什么能拆成 vLLM + torch**：vLLM 以 embedding/pooling 模式加载主干，设
  `pooling_type=LAST, normalize=False`，得到的正是“最后 token 的最终层 hidden state”，
  与训练时分类头的输入完全一致，因此可以直接接到单独保存的分类头上。
- **权重共享 (weight tying)**：Qwen2.5-0.5B-Instruct 的 embedding 与 lm-head 共享权重。
  导出 backbone 时只保留 `Qwen2Model`（含 `embed_tokens`），丢弃 lm_head 不影响编码；
  vLLM 以 pooling 模式加载也不需要 lm_head，可正常加载。
- **一致性**：训练、torch 推理、vLLM 推理都走 `prompt_utils.build_prompt`，并以
  `add_special_tokens=False` 套 chat template，保证三处 token 序列一致。
```
