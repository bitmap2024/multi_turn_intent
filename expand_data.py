"""将已有 raw jsonl 按 user 轮次展开，提升数据利用率。

输入（每行一条多轮对话，history 里 user 带 label）:
  {"history": [{"role":"user","content":"...","label":"chat"}, ...], "current_user":"...", "label":"standby"}

输出（每行一条训练样本）:
  {"history": [], "current_user": "...", "label": "chat"}
  {"history": [...], "current_user": "...", "label": "standby"}
"""
import argparse
import json

from sample_utils import expand_conversation


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="in_file", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    n_in, n_out = 0, 0
    with open(args.in_file, "r", encoding="utf-8") as fin, open(args.out, "w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            n_in += 1
            row = json.loads(line)
            for s in expand_conversation(row):
                fout.write(json.dumps(s, ensure_ascii=False) + "\n")
                n_out += 1
    print(f"展开完成: {n_in} 条对话 -> {n_out} 条训练样本 -> {args.out}")


if __name__ == "__main__":
    main()
