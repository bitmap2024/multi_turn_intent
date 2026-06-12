"""把 data/ 下的 jsonl 原地转换为新对话格式 {"messages": [...]}。

规则:
- user 开头、user/ai 交替、user 结尾；
- 每个 user 带 label（旧数据 history 里无 label 的 user 默认 "chat"，最后一句用原 label）；
- 结构不符合的对话直接丢弃；
- 原文件转换前备份到 data/_pre_convert_backup/。

用法:
  python convert_data.py                 # 转换 data/ 下全部 *.jsonl
  python convert_data.py a.jsonl b.jsonl # 仅转换指定文件
"""
import glob
import json
import os
import shutil
import sys

from sample_utils import parse_conversation

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
BACKUP_DIR = os.path.join(DATA_DIR, "_pre_convert_backup")


def convert_file(path: str) -> None:
    kept, dropped = 0, 0
    out_lines = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                dropped += 1
                continue
            msgs = parse_conversation(obj)
            if not msgs:
                dropped += 1
                continue
            out_lines.append(json.dumps({"messages": msgs}, ensure_ascii=False))
            kept += 1

    os.makedirs(BACKUP_DIR, exist_ok=True)
    shutil.copy2(path, os.path.join(BACKUP_DIR, os.path.basename(path)))

    with open(path, "w", encoding="utf-8") as f:
        for ln in out_lines:
            f.write(ln + "\n")
    print(f"{os.path.basename(path):16s} 保留 {kept:5d}  丢弃 {dropped:4d}")


def main() -> None:
    if len(sys.argv) > 1:
        files = [p if os.path.isabs(p) else os.path.join(DATA_DIR, p) for p in sys.argv[1:]]
    else:
        files = sorted(glob.glob(os.path.join(DATA_DIR, "*.jsonl")))
    if not files:
        print("没有找到 jsonl 文件")
        return
    print(f"备份目录: {BACKUP_DIR}")
    for path in files:
        if os.path.dirname(path).endswith("_pre_convert_backup"):
            continue
        convert_file(path)


if __name__ == "__main__":
    main()
