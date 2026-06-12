"""torch / transformers 推理（验证用）: 直接加载完整的 SequenceClassification 模型。

用于和 vLLM 路径对拍，确认拆分后的分类头推理结果一致。
"""
import argparse
from typing import Dict, List, Tuple

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from prompt_utils import build_prompt


class TorchIntentClassifier:
    def __init__(self, model_dir: str, max_length: int = 512, device: str | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir, torch_dtype=torch.float32)
        self.model.to(self.device).eval()
        self.id2label = {int(k): v for k, v in self.model.config.id2label.items()}

    @torch.inference_mode()
    def predict(self, current_user: str, history: List[Dict[str, str]] | None = None) -> Tuple[str, float, Dict[str, float]]:
        prompt = build_prompt(self.tokenizer, current_user, history)
        enc = self.tokenizer(
            prompt, return_tensors="pt", truncation=True,
            max_length=self.max_length, add_special_tokens=False,
        ).to(self.device)
        logits = self.model(**enc).logits.squeeze(0)
        probs = torch.softmax(logits, dim=-1)
        scores = {self.id2label[i]: float(p) for i, p in enumerate(probs.tolist())}
        top_id = int(torch.argmax(probs).item())
        return self.id2label[top_id], float(probs[top_id]), dict(sorted(scores.items(), key=lambda x: -x[1]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", default="outputs")
    parser.add_argument("--text", default="那火山爆发会怎么样？")
    args = parser.parse_args()

    clf = TorchIntentClassifier(args.model_dir)
    history = [
        {"role": "user", "content": "火山是什么类型的地质结构？"},
        {"role": "assistant", "content": "火山是地壳表面的裂口或开口，岩浆、气体可由此喷发至地表。"},
    ]
    label, score, all_scores = clf.predict(args.text, history)
    print(f"text: {args.text}")
    print(f"intent: {label}  ({score:.4f})")
    print("top5:", list(all_scores.items())[:5])


if __name__ == "__main__":
    main()
