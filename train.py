"""Step2: 用 Qwen2.5-0.5B-Instruct 作编码器 + 分类头，做多轮意图分类。

实现方式: 直接使用 transformers 的 Qwen2ForSequenceClassification
（其结构 = Qwen2Model 主干 + score 线性分类头，取“最后一个非 pad token”的
hidden state 做分类），这与 vLLM 的 LAST pooling 语义一致，便于后续拆分推理。

训练结束后会导出三份产物，供不同推理方式使用:
  <output_dir>/                 完整 SequenceClassification 模型（torch 推理）
  <output_dir>/backbone/        纯 Qwen2 主干（给 vLLM 加载提 hidden）
  <output_dir>/classifier_head.pt  分类头权重 + id2label（vLLM 路径用）
  <output_dir>/labels.json      id2label 映射
"""
import argparse
import json
import os
import pdb
import numpy as np
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from dataset import IntentCollator, IntentDataset, load_jsonl, split_rows
from intents import ID2LABEL, LABEL2ID, NUM_LABELS


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = float((preds == labels).mean())
    # macro F1
    f1s = []
    for c in range(NUM_LABELS):
        tp = int(((preds == c) & (labels == c)).sum())
        fp = int(((preds == c) & (labels != c)).sum())
        fn = int(((preds != c) & (labels == c)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        f1s.append(f1)
    return {"accuracy": acc, "macro_f1": float(np.mean(f1s))}


def export_for_inference(model, tokenizer, output_dir: str) -> None:
    backbone_dir = os.path.join(output_dir, "backbone")
    os.makedirs(backbone_dir, exist_ok=True)
    # 纯 Qwen2 主干（embed_tokens 权重会被保存；lm_head 与 embedding 共享，丢弃 lm_head 不影响）
    model.model.save_pretrained(backbone_dir, safe_serialization=True)
    tokenizer.save_pretrained(backbone_dir)

    # 分类头（Qwen2ForSequenceClassification.score 为 Linear(hidden, num_labels, bias=False)）
    head = {
        "weight": model.score.weight.detach().cpu().to(torch.float32),
        "bias": model.score.bias.detach().cpu().to(torch.float32) if model.score.bias is not None else None,
        "hidden_size": int(model.config.hidden_size),
        "num_labels": int(model.config.num_labels),
        "id2label": ID2LABEL,
    }
    torch.save(head, os.path.join(output_dir, "classifier_head.pt"))

    with open(os.path.join(output_dir, "labels.json"), "w", encoding="utf-8") as f:
        json.dump({"id2label": {str(k): v for k, v in ID2LABEL.items()}}, f, ensure_ascii=False, indent=2)
    print(f"[export] backbone -> {backbone_dir}")
    print(f"[export] classifier_head -> {os.path.join(output_dir, 'classifier_head.pt')}")


def peek_samples(dataset, tokenizer, n: int = 3) -> None:
    """打印前 n 条真正进入模型的样本，核对 system / tokenizer 是否符合预期。"""
    n = min(n, len(dataset))
    print(f"\n========== 样本观察（前 {n} 条进入模型的样本）==========")
    for i in range(n):
        item = dataset[i]
        ids = item["input_ids"]
        text = tokenizer.decode(ids, skip_special_tokens=False)
        print(f"\n----- sample[{i}]  label_id={item['labels']}  ID2LABEL={ID2LABEL.get(item['labels'])}  num_tokens={len(ids)} -----")
        print(f"[decoded prompt]\n{text}")
        print(f"[input_ids head] {ids[:20]}")
        print(f"[input_ids tail] {ids[-10:]}")
    print("\n========== 样本观察结束 ==========\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name_or_path", default="/root/autodl-tmp/hf_models/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--data_file", default="/root/code/multi_turn_intent/data/raw.jsonl", help="单文件，自动分层划分 train/val")
    parser.add_argument("--train_file", default=None)
    parser.add_argument("--val_file", default=None)
    parser.add_argument("--output_dir", default="/root/code/multi_turn_intent/checkpoints")
    parser.add_argument("--max_length", type=int, default=4096)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--eval_batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--save_steps", type=int, default=100)
    parser.add_argument("--bf16", action="store_true", default=True)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name_or_path,
        num_labels=NUM_LABELS,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        torch_dtype=torch.bfloat16 if args.bf16 else torch.float32,
    )
    model.config.pad_token_id = tokenizer.pad_token_id

    if args.train_file and args.val_file:
        train_rows = load_jsonl(args.train_file)
        val_rows = load_jsonl(args.val_file)
    else:
        conv_rows = load_jsonl(args.data_file, expand=False)
        if not conv_rows:
            raise SystemExit(f"没有读到有效样本: {args.data_file}，请先运行 gen_data.py")
        train_rows, val_rows = split_rows(conv_rows, val_ratio=args.val_ratio, expand=True)
    print(f"train={len(train_rows)}  val={len(val_rows)}  (已按 user 轮次展开)")

    train_ds = IntentDataset(train_rows, tokenizer, max_length=args.max_length)
    val_ds = IntentDataset(val_rows, tokenizer, max_length=args.max_length)
    collator = IntentCollator(tokenizer)

    peek_samples(train_ds, tokenizer, n=3)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        logging_steps=args.logging_steps,
        eval_strategy="steps",
        eval_steps=args.save_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        bf16=args.bf16,
        report_to=["tensorboard"],
        logging_dir=os.path.join(args.output_dir, "logs"),
        gradient_checkpointing=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        compute_metrics=compute_metrics,
    )
    trainer.train()
    metrics = trainer.evaluate()
    print("final eval:", metrics)

    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    export_for_inference(model, tokenizer, args.output_dir)


if __name__ == "__main__":
    main()
