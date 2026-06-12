"""意图标签定义、描述以及共享常量。

整个项目（数据生成 / 训练 / 推理）都从这里读取标签顺序，
确保 id2label 在各环节严格一致。
"""

# 固定的 system prompt（与训练语料一致，推理时也要用同一份）
SYSTEM_PROMPT = """
你是一个语音陪伴设备的多轮对话语义理解模型。请结合历史对话记录、当前用户输入、设备状态和传感器状态，理解当前用户输入在上下文中的真实意图。
同一句用户输入，在不同上下文中可能对应不同意图。需要重点理解上下文延续、话题切换、场景沉浸、设备控制、传感器信号和无语义噪声之间的区别。
"""

# 标签顺序即 id 顺序，请勿随意调整（会影响已训练模型的 id2label 映射）
INTENTS = [
    "chat",
    "flirt",
    "sex",
    "clench-penis",
    "volume-up",
    "volume-down",
    "standby",
    "shutdown",
    "bettery",
    "cosplay",
    "profile",
    "soothe-sleep",
    "web-search",
    "no-semantic",
]

# 每个意图的中文说明，仅用于驱动 SaaS LLM 生成多样化语料
INTENT_DESCRIPTIONS = {
    "chat": "普通闲聊、知识问答、日常对话、追问、寒暄等通用对话，不属于任何设备控制或特定情感指令。",
    "flirt": "调情、暧昧、表达好感、撒娇、亲密，男性视角对女性说的话，必须有文本表达+可能胸部，屁股传感器的数据，比如舒服嘛？大不大，胸部/屁股传感器检测到有插入",
    "sex": "明确的性爱过程中男性视角的表达，必须有文本表达+下体传感器的数据，比如舒服嘛？大不大，下体传感器检测到有插入",
    "clench-penis": "用户希望设备执行“夹紧 / 收缩 / 收缩夹持”这一类物理动作的指令。",
    "volume-up": "希望把音量调大、声音再大一点。",
    "volume-down": "希望把音量调小、声音轻一点、小声点。",
    "standby": "让设备进入待机 / 休眠 / 暂停 / 先停一下的状态。",
    "shutdown": "让设备关机 / 关闭 / 退出 / 不用了。",
    "bettery": "询问电量、还剩多少电、能用多久、是否需要充电。",
    "cosplay": "请求进行角色扮演，扮演某个女性从事职业，如空姐，spa技师...",
    "profile": "用户询问ai女友的人设信息，例如名字、年龄、称呼、偏好，那些功能，如何设定一些功能等",
    "soothe-sleep": "希望被哄睡、安抚入睡、讲睡前故事、放松助眠。",
    "web-search": "用户当前的表达需要联网检索才能回答，例如查天气、查新闻、查实时信息、问当前时间地点相关事实等。",
    "no-semantic": "句子含义完全不知道是什么意思,主要是asr识别错误，或者是背景音的收录,asr转录出无意义的内容",
}

LABEL2ID = {label: i for i, label in enumerate(INTENTS)}
ID2LABEL = {i: label for i, label in enumerate(INTENTS)}
NUM_LABELS = len(INTENTS)


def validate_label(label: str) -> bool:
    return label in LABEL2ID
