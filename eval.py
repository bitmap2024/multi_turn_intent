"""在验证集上评估: 每类 precision/recall/F1 + 混淆矩阵。

两种取验证集的方式:
  1) --eval_file xxx.jsonl              直接指定评估文件
  2) --data_file data/raw.jsonl        用与训练相同的 seed/val_ratio 复现验证集划分
"""
import argparse

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from dataset import IntentCollator, IntentDataset, load_jsonl, split_rows
from intents import ID2LABEL, INTENTS, LABEL2ID, NUM_LABELS


@torch.inference_mode()
def predict_all(model, tokenizer, rows, max_length, batch_size, device):
    ds = IntentDataset(rows, tokenizer, max_length=max_length)
    coll = IntentCollator(tokenizer)
    preds, golds = [], []
    for i in range(0, len(ds), batch_size):
        feats = [ds[j] for j in range(i, min(i + batch_size, len(ds)))]
        batch = coll(feats)
        labels = batch.pop("labels")
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(**batch).logits
        preds.extend(torch.argmax(logits, dim=-1).cpu().tolist())
        golds.extend(labels.tolist())
    return golds, preds


def report(golds, preds):
    n = NUM_LABELS
    cm = [[0] * n for _ in range(n)]
    for g, p in zip(golds, preds):
        cm[g][p] += 1

    print("\n每类指标:")
    print(f"{'label':14s} {'prec':>7s} {'recall':>7s} {'f1':>7s} {'support':>8s}")
    print("-" * 48)
    f1s, precs, recs, supports = [], [], [], []
    for c in range(n):
        tp = cm[c][c]
        fp = sum(cm[r][c] for r in range(n)) - tp
        fn = sum(cm[c]) - tp
        support = sum(cm[c])
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        precs.append(prec); recs.append(rec); f1s.append(f1); supports.append(support)
        print(f"{ID2LABEL[c]:14s} {prec:7.3f} {rec:7.3f} {f1:7.3f} {support:8d}")

    total = sum(supports)
    acc = sum(cm[c][c] for c in range(n)) / total if total else 0.0
    macro_f1 = sum(f1s) / n
    weighted_f1 = sum(f1s[c] * supports[c] for c in range(n)) / total if total else 0.0
    print("-" * 48)
    print(f"{'accuracy':14s} {'':7s} {'':7s} {acc:7.3f} {total:8d}")
    print(f"{'macro avg':14s} {sum(precs)/n:7.3f} {sum(recs)/n:7.3f} {macro_f1:7.3f} {total:8d}")
    print(f"{'weighted avg':14s} {'':7s} {'':7s} {weighted_f1:7.3f} {total:8d}")

    # 混淆矩阵(行=真实, 列=预测), 用缩写表头
    print("\n混淆矩阵 (行=真实 / 列=预测):")
    abbr = [lab[:6] for lab in INTENTS]
    header = " " * 14 + "".join(f"{a:>7s}" for a in abbr)
    print(header)
    for c in range(n):
        row = "".join(f"{cm[c][k]:7d}" for k in range(n))
        print(f"{ID2LABEL[c]:14s}{row}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", default="outputs")
    parser.add_argument("--eval_file", default=None)
    parser.add_argument("--data_file", default="data/raw.jsonl")
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir, torch_dtype=torch.float32)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.to(device).eval()

    if args.eval_file:
        rows = load_jsonl(args.eval_file, expand=True)
    else:
        conv_rows = load_jsonl(args.data_file, expand=False)
        _, rows = split_rows(conv_rows, val_ratio=args.val_ratio, expand=True)
    if not rows:
        raise SystemExit("没有读到评估样本")
    print(f"评估样本数: {len(rows)}")

    golds, preds = predict_all(model, tokenizer, rows, args.max_length, args.batch_size, device)
    report(golds, preds)


if __name__ == "__main__":
    main()
