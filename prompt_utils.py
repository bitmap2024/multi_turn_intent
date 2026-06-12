"""把 (system, history, current_user) 转成喂给 Qwen2.5 编码器的 prompt 字符串。

训练、torch 推理、vLLM 推理三处都调用本函数，保证 token 序列完全一致，
这样“最后一个 token 的 hidden state”在三处含义相同，分类头才可复用。
"""
import json
from typing import Dict, List

from intents import SYSTEM_PROMPT


def _format_history(history: List[Dict[str, str]] | None) -> List[Dict[str, str]]:
    """把 history 规范成 [{"role": "user"/"ai", "content": ...}] 形式（assistant→ai）。"""
    items: List[Dict[str, str]] = []
    for turn in history or []:
        role = turn.get("role")
        if role == "assistant":
            role = "ai"
        if role in ("user", "ai"):
            items.append({"role": role, "content": turn.get("content", "")})
    return items


def build_user_content(
    current_user: str,
    history: List[Dict[str, str]] | None = None,
) -> str:
    """拼成单条 user 文本：历史对话记录 + 当前用户输入 + 引导语。"""
    hist_str = json.dumps(_format_history(history), ensure_ascii=False)
    cur_str = json.dumps({"role": "user", "content": current_user}, ensure_ascii=False)
    return (
        f"历史对话记录：{hist_str}，"
        f"当前用户输入：{cur_str}，"
        f"结合对话记录，当前用户输入意图是"
    )


def build_messages(
    current_user: str,
    history: List[Dict[str, str]] | None = None,
    system: str | None = None,
) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": system or SYSTEM_PROMPT},
        {"role": "user", "content": build_user_content(current_user, history)},
    ]


def build_prompt(
    tokenizer,
    current_user: str,
    history: List[Dict[str, str]] | None = None,
    system: str | None = None,
) -> str:
    """返回一段以 `<|im_start|>assistant\\n` 结尾的 prompt 字符串。

    使用 add_generation_prompt=True，使最后一个 token 处于 assistant 起始位置，
    其 hidden state 可视作对整段对话+当前输入的语义汇总。
    """
    messages = build_messages(current_user, history, system)
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
