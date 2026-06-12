"""Step1: 调用 SaaS LLM 生成多轮对话意图识别语料。

数据格式（每行一条**完整多轮对话**）:
{
  "messages": [
    {"role": "user", "content": "我回来了", "label": "chat"},
    {"role": "ai",   "content": "欢迎回来..."},
    {"role": "user", "content": "先待着别说话", "label": "standby"}
  ]
}

约束: user 开头、user/ai 交替、user 结尾，每个 user 都带 label。
训练时会自动按 user 轮次展开为多条样本，不浪费中间轮次。
"""
import argparse
import json
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List

from openai import OpenAI

from intents import INTENT_DESCRIPTIONS, INTENTS, validate_label
from sample_utils import anchor_label, parse_conversation

_write_lock = threading.Lock()


def get_client() -> OpenAI:
    api_key = os.environ.get("LLM_API_KEY")
    if not api_key:
        raise SystemExit("请先设置环境变量 LLM_API_KEY")
    base_url = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")
    return OpenAI(api_key=api_key, base_url=base_url)


def build_gen_prompt(label: str, n: int, max_history_turns: int) -> str:
    # other_labels = ", ".join(l for l in INTENTS if l != label)
    intent_descriptions = json.dumps(INTENT_DESCRIPTIONS, ensure_ascii=False)
    return f"""
# Role
你是一位资深的对话数据生成专家，专注于为“AI语音陪伴女友”设备构建高质量、高拟真度的多轮对话训练集。

# Task
请生成 {n} 条多轮对话训练样本。

# Context & Constraints
意图标签池：[{", ".join(INTENTS)}]
意图标签池各个标签的含义：{intent_descriptions}
（注意：必须仅从上述标签池中选择。）

## 1. 核心核心规则：意图延续性与场景惯性
大语言模型在生成时极易陷入每轮都切换意图的误区，请严格遵守以下【意图惯性】原则：
- **意图分类**：
  - **沉浸式意图**（如 cosplay, flirt, sex,等）：具有极强的**上下文演进性**。一旦用户开启此类意图，后续的 2-3 轮 user 意图必须**顺着这个场景继续深入**，严禁在下一轮立即跳回 `chat`。
  - **功能式意图**（如 volume_up, web_search等）：属于**单次触发**，一问一答后即可切换。
- **自然演进，拒绝出戏**：在沉浸式场景中，意图的改变应该是渐进的（例如：`cosplay` 渐进演变为 `flirt` 是合理的；但 `cosplay` 突然变成问天气的 `weather` 或日常闲聊 `chat` 是不合理的，除非用户明确说“不玩了”）。

## 2. 场景与人设设定
- **对话背景**：用户与 AI 女友的日常语音互动，AI 女友可以有具体的、贴合性格的昵称。
- **语音真实性**：文本必须高度还原真实语音交互场景，包含：短句、省略语、口语化表达、语气助词（如“嗯、哎、啊”）、自然的追问或打断等，绝不能像机器朗读或书面作文。

## 3. 轮次与结构规则
- 数据结构为 `messages` 数组，`role` 仅限 "user" 和 "ai"。
- **交替规则**：必须以 "user" 开头，"user" 和 "ai" 严格交替，并以 "user" 结尾。
- **长度限制**：总条数必须为奇数，范围限制在 1 ~ {max_history_turns} 条（即 user 始终比 ai 多一条）。
- **对象**：每个 "user" 的消息**必须**带有 `label` 字段；"ai" 的消息**严禁**带有 `label` 字段。

## 4. 正确示例（严格参考此延续性强度）
当生成涉及 `cosplay` 等沉浸式标签时，应如同下例一般维持情境，而不是一轮就结束：
```json
{{
  "messages": [
    {{"role": "user", "content": "宝贝，从现在开始你是我刚入职的小秘书，我是老板，听懂了吗？", "label": "cosplay"}},
    {{"role": "ai", "content": "啊……好、好的老板！那……需要先帮您把咖啡泡好吗？"}},
    {{"role": "user", "content": "嗯，顺便把今天下午的日程表拿给我看看。", "label": "cosplay"}},
    {{"role": "ai", "content": "这是日程表，下午两点有个跨国会议。老板，我……我这样汇报还可以吗？"}},
    {{"role": "user", "content": "表现不错，过来坐我旁边，帮我揉揉肩膀。", "label": "flirt"}}
  ]
}}
"""


def repair_json_text(text: str) -> str:
    s = text.strip()
    s = s.replace("\u201c", '"').replace("\u201d", '"').replace("\u2018", "'").replace("\u2019", "'")
    s = re.sub(r",\s*([\]}])", r"\1", s)
    return s


def extract_response_text(resp) -> str:
    parts: List[str] = []
    msg = resp.choices[0].message
    for attr in ("content", "reasoning_content", "reasoning"):
        val = getattr(msg, attr, None)
        if isinstance(val, str) and val.strip():
            parts.append(val.strip())
    extra = getattr(msg, "model_extra", None) or {}
    if isinstance(extra, dict):
        for key in ("reasoning_content", "reasoning", "content"):
            val = extra.get(key)
            if isinstance(val, str) and val.strip():
                parts.append(val.strip())
    seen, merged = set(), []
    for p in parts:
        if p not in seen:
            seen.add(p)
            merged.append(p)
    return "\n".join(merged)


def unwrap_samples(data: Any) -> List[Dict]:
    if isinstance(data, list):
        return [x for x in data if isinstance(x, dict)]
    if isinstance(data, dict):
        for key in ("samples", "data", "items"):
            val = data.get(key)
            if isinstance(val, list):
                return [x for x in val if isinstance(x, dict)]
        if "messages" in data or "current_user" in data:
            return [data]
    return []


def extract_json_objects(text: str) -> List[Dict]:
    objs, decoder, i, n = [], json.JSONDecoder(), 0, len(text)
    while i < n:
        if text[i] == "{":
            try:
                obj, end = decoder.raw_decode(text, i)
                if isinstance(obj, dict) and ("messages" in obj or "current_user" in obj):
                    objs.append(obj)
                i = max(end, i + 1)
            except json.JSONDecodeError:
                i += 1
        else:
            i += 1
    return objs


def parse_llm_samples(text: str) -> List[Dict]:
    if not text or not text.strip():
        raise ValueError("模型返回为空")
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\n?", "", cleaned)
        cleaned = re.sub(r"\n?```\s*$", "", cleaned).strip()
    candidates = [cleaned, repair_json_text(cleaned)]
    for left, right in (("{", "}"), ("[", "]")):
        s, e = cleaned.find(left), cleaned.rfind(right)
        if s != -1 and e != -1 and e > s:
            candidates.append(repair_json_text(cleaned[s : e + 1]))
    seen, errors = set(), []
    for cand in candidates:
        if not cand or cand in seen:
            continue
        seen.add(cand)
        try:
            samples = unwrap_samples(json.loads(cand))
            if samples:
                return samples
        except json.JSONDecodeError as ex:
            errors.append(str(ex))
    objs = extract_json_objects(cleaned)
    if objs:
        return objs
    raise ValueError(errors[0] if errors else "无法解析")


def clean_sample(raw: Dict, anchor: str, max_history_turns: int) -> Dict | None:
    """解析为规范 messages，并要求最后一个 user 的 label 等于本批次锚定意图。"""
    msgs = parse_conversation(raw)
    if not msgs:
        return None
    if len(msgs) > max_history_turns:
        return None
    if anchor_label(msgs) != anchor:
        return None
    return {"messages": msgs}


def call_llm(client: OpenAI, model: str, prompt: str, use_json_mode: bool) -> str:
    kwargs: Dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": "只输出合法 JSON，不要 markdown。"},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.9,
    }
    if use_json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    if os.environ.get("LLM_ENABLE_THINKING", "").lower() in ("1", "true", "yes"):
        kwargs["extra_body"] = {"thinking": {"type": "enabled"}}
    resp = client.chat.completions.create(**kwargs)
    return extract_response_text(resp)


def gen_batch(
    client: OpenAI, model: str, label: str, n: int, max_history_turns: int,
    retries: int = 3, use_json_mode: bool = True, debug_dir: str | None = None,
) -> List[Dict]:
    last_err = ""
    text = ""
    for attempt in range(1, retries + 1):
        req_n = n if attempt == 1 else max(3, n // (2 ** (attempt - 1)))
        try:
            prompt = build_gen_prompt(label, req_n, max_history_turns)
            text = call_llm(client, model, prompt, use_json_mode)
            print(f"prompt: {prompt}")
            print(f"text: {text}")
            arr = parse_llm_samples(text)
            samples = []
            for raw in arr:
                s = clean_sample(raw, label, max_history_turns)
                if s:
                    samples.append(s)
            if samples:
                return samples[:n]
            last_err = "解析成功但无有效样本"
        except Exception as e:  # noqa: BLE001
            last_err = str(e)
        if debug_dir and last_err:
            os.makedirs(debug_dir, exist_ok=True)
            with open(os.path.join(debug_dir, f"{label}_{int(time.time()*1000)}.txt"), "w", encoding="utf-8") as f:
                f.write(f"error: {last_err}\n\n{text}")
        if attempt < retries:
            time.sleep(1.5 * attempt)
            print(f"[retry] {label} 第{attempt}次失败: {last_err}")
    print(f"[warn] {label} 批次失败: {last_err}")
    return []


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/raw.jsonl")
    parser.add_argument("--per-intent", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--max-history-turns", type=int, default=20)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--no-json-mode", action="store_true")
    parser.add_argument("--debug-dir", default="data/gen_debug")
    parser.add_argument("--intents", default="")
    args = parser.parse_args()

    client = get_client()
    model = os.environ.get("LLM_MODEL", "gpt-4o-mini")
    target_intents = [s.strip() for s in args.intents.split(",") if s.strip()] or list(INTENTS)
    missing = [lab for lab in target_intents if lab not in INTENT_DESCRIPTIONS]
    if missing:
        raise SystemExit(f"缺少 INTENT_DESCRIPTIONS: {missing}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tasks = []
    for label in target_intents:
        rem = args.per_intent
        while rem > 0:
            tasks.append((label, min(args.batch_size, rem)))
            rem -= min(args.batch_size, rem)
    random.shuffle(tasks)

    counts = {l: 0 for l in target_intents}
    total = 0
    use_json = not args.no_json_mode
    with open(args.out, "w", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(gen_batch, client, model, lab, n, args.max_history_turns, args.retries, use_json, args.debug_dir): lab
            for lab, n in tasks
        }
        for fut in as_completed(futures):
            lab = futures[fut]
            try:
                samples = fut.result()
            except Exception as e:  # noqa: BLE001
                print(f"[warn] {lab} 异常: {e}")
                samples = []
            with _write_lock:
                for s in samples:
                    fout.write(json.dumps(s, ensure_ascii=False) + "\n")
                    counts[lab] += 1
                    total += 1
                fout.flush()
            print(f"[ok] {lab}: +{len(samples)}  (累计 {total})")

    print("\n生成完成（对话条数，按最后一个 user 的意图统计）:")
    for lab in target_intents:
        print(f"  {lab:14s}: {counts.get(lab, 0)}")
    print(f"总计: {total} 条对话 -> {args.out}")
    print("训练时会自动将每条对话按 user 轮次展开为多条样本。")


if __name__ == "__main__":
    main()
