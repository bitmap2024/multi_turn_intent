"""多轮对话格式解析与训练样本展开。

磁盘格式（每行一条对话）:
{
  "messages": [
    {"role": "user", "content": "我回来了", "label": "chat"},
    {"role": "ai",   "content": "欢迎回来亲爱的..."},
    {"role": "user", "content": "先待着别说话", "label": "standby"}
  ]
}

约束: user 开头、user/ai 严格交替、user 结尾，且每个 user 必须带合法 label。
不满足的对话直接丢弃。

展开: 每个 user 轮次 → 一条训练样本
  {"history": [{role: user/assistant, content}...], "current_user": str, "label": str}
（history 里把 ai 统一成 assistant，供 chat template 使用）
"""
from typing import Dict, List, Optional

from intents import validate_label

DEFAULT_LABEL = "chat"  # 旧数据 history 中无 label 的 user 默认意图


def parse_conversation(obj) -> Optional[List[Dict]]:
    """把任意输入（新格式 / 旧格式 / 裸列表）解析成规范 messages，非法返回 None。"""
    if isinstance(obj, list):
        raw = obj
    elif isinstance(obj, dict):
        if isinstance(obj.get("messages"), list):
            raw = obj["messages"]
        elif "history" in obj or "current_user" in obj:
            # 旧格式: history + current_user
            raw = list(obj.get("history") or [])
            cu = (obj.get("current_user") or "").strip()
            if cu:
                raw = raw + [{"role": "user", "content": cu, "label": obj.get("label")}]
        else:
            return None
    else:
        return None

    msgs: List[Dict] = []
    for t in raw:
        if not isinstance(t, dict):
            return None
        role = t.get("role")
        content = t.get("content")
        if not isinstance(content, str) or not content.strip():
            return None
        if role in ("ai", "assistant"):
            role = "ai"
        elif role == "user":
            role = "user"
        else:
            return None
        entry: Dict = {"role": role, "content": content.strip()}
        if role == "user":
            lbl = t.get("label")
            if not lbl or not validate_label(lbl):
                lbl = DEFAULT_LABEL
            entry["label"] = lbl
        msgs.append(entry)

    # 结构校验: 非空、user 开头、user 结尾、严格交替
    if not msgs or msgs[0]["role"] != "user" or msgs[-1]["role"] != "user":
        return None
    for i, m in enumerate(msgs):
        if m["role"] != ("user" if i % 2 == 0 else "ai"):
            return None
    return msgs


def anchor_label(messages: List[Dict]) -> str:
    """最后一个 user 的 label，用于分层划分。"""
    for m in reversed(messages):
        if m["role"] == "user":
            return m.get("label", DEFAULT_LABEL)
    return DEFAULT_LABEL


def expand_messages(messages: List[Dict]) -> List[Dict]:
    """每个 user 轮次 → 一条训练样本。"""
    out: List[Dict] = []
    for i, turn in enumerate(messages):
        if turn["role"] != "user":
            continue
        label = turn.get("label")
        if not label or not validate_label(label):
            continue
        history = [
            {"role": ("assistant" if p["role"] == "ai" else "user"), "content": p["content"]}
            for p in messages[:i]
        ]
        out.append({
            "history": history,
            "current_user": turn["content"],
            "label": label,
        })
    return out


def expand_conversations(rows: List) -> List[Dict]:
    """批量: 原始对话对象(任意格式) → 展开后的训练样本。"""
    expanded: List[Dict] = []
    for row in rows:
        msgs = parse_conversation(row)
        if msgs:
            expanded.extend(expand_messages(msgs))
    return expanded


def expand_conversation(obj) -> List[Dict]:
    """单条对话展开（供 expand_data.py 使用）。"""
    msgs = parse_conversation(obj)
    return expand_messages(msgs) if msgs else []
