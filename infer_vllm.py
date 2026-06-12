"""推理(生产路径): vLLM 跑 Qwen2 主干提取 hidden state，分类头用 torch 推理。

为什么能这样拆:
  Qwen2ForSequenceClassification = Qwen2 主干 + score 线性头，取“最后一个 token”的
  hidden state 分类。我们让 vLLM 以 embedding(pooling) 模式加载导出的 backbone，
  配置 LAST pooling 且 normalize=False，得到的就是“最后 token 的最终层 hidden state”，
  与训练时分类头的输入完全一致。再把这个向量喂给单独保存的分类头即可。

关于权重共享(weight tying):
  Qwen2.5-0.5B-Instruct 的 embedding 与 lm_head 共享权重。导出 backbone 时我们只保留
  Qwen2Model（含 embed_tokens 权重），丢弃 lm_head 不影响编码；vLLM 以 pooling 模式
  加载时也不需要 lm_head，因此可以正常加载。

为保证 token 序列与训练完全一致，这里自己用 HF tokenizer 套用 chat template 并
add_special_tokens=False 得到 token id，再以 TokensPrompt 形式传给 vLLM。
"""
import argparse
from typing import Dict, List, Tuple

import torch
from transformers import AutoTokenizer

from prompt_utils import build_prompt


class VLLMIntentClassifier:
    def __init__(self, backbone_dir: str, head_path: str, max_length: int = 512, gpu_mem: float = 0.6):
        from vllm import LLM
        from vllm.config import PoolerConfig

        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(backbone_dir, use_fast=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # 分类头权重
        head = torch.load(head_path, map_location="cpu")
        self.W = head["weight"].to(torch.float32)            # (num_labels, hidden)
        self.b = head["bias"].to(torch.float32) if head.get("bias") is not None else None
        self.id2label = {int(k): v for k, v in head["id2label"].items()}

        # vLLM 以 embedding/pooling 模式加载主干, LAST pooling + 不归一化 => 最后 token 原始 hidden
        self.llm = LLM(
            model=backbone_dir,
            task="embed",
            override_pooler_config=PoolerConfig(pooling_type="LAST", normalize=False),
            enforce_eager=True,
            gpu_memory_utilization=gpu_mem,
            max_model_len=max_length,
        )

    def _to_token_prompt(self, current_user: str, history: List[Dict[str, str]] | None):
        from vllm import TokensPrompt

        prompt = build_prompt(self.tokenizer, current_user, history)
        ids = self.tokenizer(
            prompt, truncation=True, max_length=self.max_length, add_special_tokens=False
        )["input_ids"]
        return TokensPrompt(prompt_token_ids=ids)

    def _classify(self, embeddings: torch.Tensor) -> List[Tuple[str, float, Dict[str, float]]]:
        logits = embeddings @ self.W.t()
        if self.b is not None:
            logits = logits + self.b
        probs = torch.softmax(logits, dim=-1)
        results = []
        for row in probs:
            scores = {self.id2label[i]: float(p) for i, p in enumerate(row.tolist())}
            top_id = int(torch.argmax(row).item())
            results.append((self.id2label[top_id], float(row[top_id]),
                            dict(sorted(scores.items(), key=lambda x: -x[1]))))
        return results

    def predict_batch(self, items: List[Dict]) -> List[Tuple[str, float, Dict[str, float]]]:
        """items: [{"current_user": str, "history": [...]}, ...]"""
        prompts = [self._to_token_prompt(it["current_user"], it.get("history")) for it in items]
        outs = self.llm.embed(prompts)
        embs = torch.tensor([o.outputs.embedding for o in outs], dtype=torch.float32)
        return self._classify(embs)

    def predict(self, current_user: str, history: List[Dict[str, str]] | None = None):
        return self.predict_batch([{"current_user": current_user, "history": history or []}])[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone_dir", default="outputs/backbone")
    parser.add_argument("--head_path", default="outputs/classifier_head.pt")
    parser.add_argument("--text", default="那火山爆发会怎么样？")
    args = parser.parse_args()

    clf = VLLMIntentClassifier(args.backbone_dir, args.head_path)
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
