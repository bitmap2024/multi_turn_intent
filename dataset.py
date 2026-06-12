"""数据加载、prompt 编码、对话展开与训练/验证集划分。"""
import json
import random
from typing import Dict, List

import torch
from torch.utils.data import Dataset

from intents import LABEL2ID
from prompt_utils import build_prompt
from sample_utils import anchor_label, expand_messages, parse_conversation


def load_jsonl(path: str, expand: bool = True) -> List:
    """加载 jsonl。

    expand=False: 返回规范 messages 列表的集合（每元素为一条对话的 messages）。
    expand=True : 返回展开后的训练样本（每个 user 轮次一条）。
    非法对话直接丢弃。
    """
    convs: List[List[Dict]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            msgs = parse_conversation(obj)
            if msgs:
                convs.append(msgs)
    if expand:
        out: List[Dict] = []
        for m in convs:
            out.extend(expand_messages(m))
        return out
    return convs


def split_rows(convs: List[List[Dict]], val_ratio: float = 0.1, seed: int = 42, expand: bool = True):
    """按对话（展开前）分层划分，再分别展开，避免同一条对话泄漏到 train/val。

    传入: load_jsonl(expand=False) 得到的 messages 列表集合。
    分层依据: 每条对话最后一个 user 的 label。
    """
    by_label: Dict[str, List[List[Dict]]] = {}
    for m in convs:
        by_label.setdefault(anchor_label(m), []).append(m)
    rng = random.Random(seed)
    train_conv, val_conv = [], []
    for _, items in by_label.items():
        rng.shuffle(items)
        n_val = max(1, int(len(items) * val_ratio)) if len(items) > 1 else 0
        val_conv.extend(items[:n_val])
        train_conv.extend(items[n_val:])
    rng.shuffle(train_conv)
    rng.shuffle(val_conv)
    if not expand:
        return train_conv, val_conv
    train_rows, val_rows = [], []
    for m in train_conv:
        train_rows.extend(expand_messages(m))
    for m in val_conv:
        val_rows.extend(expand_messages(m))
    return train_rows, val_rows


class IntentDataset(Dataset):
    def __init__(self, rows: List[Dict], tokenizer, max_length: int = 512):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict:
        row = self.rows[idx]
        prompt = build_prompt(
            self.tokenizer,
            current_user=row["current_user"],
            history=row.get("history"),
            system=row.get("system"),
        )
        enc = self.tokenizer(
            prompt,
            truncation=True,
            max_length=self.max_length,
            padding=False,
            add_special_tokens=False,
        )
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "labels": LABEL2ID[row["label"]],
        }


class IntentCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.pad_id = tokenizer.pad_token_id

    def __call__(self, features: List[Dict]) -> Dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        input_ids, attn, labels = [], [], []
        for f in features:
            ids = f["input_ids"]
            pad = max_len - len(ids)
            input_ids.append(ids + [self.pad_id] * pad)
            attn.append(f["attention_mask"] + [0] * pad)
            labels.append(f["labels"])
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
