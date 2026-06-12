# 训练优化方案：整条对话单次前向 + Token 级 Mask

> 状态：**未实施（设计备忘）**。当前线上训练用的是「方案一·拆开」。
> 待训练数据量显著变大、训练吞吐成为瓶颈时，再按本文档切换到「方案二」。

---

## 1. 背景

数据集每行是一条多轮对话，**每个 `user` 轮次都带 `label`**，每个 user 轮次（连同它之前的上下文）就是一个分类样本：

```json
{"messages": [
  {"role": "user", "content": "太阳系最大的行星是哪个", "label": "chat"},
  {"role": "ai",   "content": "木星呀……"},
  {"role": "user", "content": "那第二呢", "label": "chat"},
  {"role": "ai",   "content": "土星……"},
  {"role": "user", "content": "继续", "label": "chat"}
]}
```

一条 N 个 user 轮次的对话 => N 个训练样本。

围绕「怎么把这 N 个样本喂给模型」有两种方案。

---

## 2. 两种方案对比

| | 方案一·拆开（当前实现） | 方案二·整条 + mask（本文档） |
|---|---|---|
| 模型 | `Qwen2ForSequenceClassification` | `Qwen2ForTokenClassification` |
| 一条对话 | 展开成 N 条独立序列 | 1 条序列 |
| 前向次数 | N 次（前缀被重复编码） | 1 次 |
| 计算量 | 约 O(N²) | 约 O(N) |
| 取 hidden | 每条序列最后一个非 pad token | 每个 user 决策位置 |
| loss | 每条 1 个，普通交叉熵 | 决策位算，其余 `-100` 忽略 |
| 与推理一致性 | 天然一致 | 等价（需保证决策位对齐） |
| 实现复杂度 | 低（已在跑） | 中（改模型/数据/导出/推理） |
| 适用场景 | 数据量小、求稳 | 数据量大、求训练吞吐 |

两种方案训练出的「单点分类」语义**等价**，差别只在训练吞吐和实现复杂度。

---

## 3. 方案二核心原理：两层 mask

以对话 `sys + u1 + a1 + u2 + a2 + u3` 为例，整条只编码一次：

```
sys + u1 + a1 + u2 + a2 + u3        ← 一条序列，forward 一次
       ↑         ↑         ↑
       p1        p2        p3        ← 决策位置，各出一个 label
```

### 第 1 层：因果注意力 mask（自动）

Qwen2 是 decoder，本身就是因果注意力：位置 `p2` 的 hidden state 只能 attend 到 `≤ p2` 的 token，**天然看不到 u3 及之后**。

=> 「mask 掉后续内容」这件事，causal mask 已经替我们做好，无需手动遮。
=> 因此 `p2` 处的 hidden 等价于方案一中「sys+u1+a1+u2」那条样本最后一个 token 的 hidden。

### 第 2 层：label mask = `-100`（手动）

`Qwen2ForTokenClassification` 对**每个位置**都输出 logits `[B, L, C]`。我们为每条序列构造一个 `labels [L]`：**只有决策位置填类别 id，其余全部填 `-100`**。

```
位置:    ... p1 ......... p2 ......... p3 ...(pad)
labels:  -100 .. id1 .. -100 .. id2 .. -100 .. id3 .. -100 ...
```

交叉熵默认 `ignore_index=-100`，所以只有决策位置计入 loss。

> 验证：`transformers/models/qwen2/modeling_qwen2.py` 中 `Qwen2ForTokenClassification.forward`
> 调用 `self.loss_function(logits, labels, self.config)`，最终走到
> `transformers/loss/loss_utils.py::ForTokenClassification` -> `fixed_cross_entropy(..., ignore_index=-100)`。

### 一句话总结

> **causal mask 负责「看不到未来」，`-100` label mask 负责「只在 user 决策位算 loss」。**

---

## 4. 为什么能 batch（你最容易卡住的点）

batch 里每条对话的 user 轮次数不同、决策位置不同，但都能对齐：

- 每条序列各自构造 `labels [L]`，各填各的决策位置，互不影响。
- 不同长度 => 右侧 padding，padding 位置 `attention_mask=0`、`labels=-100`。
- 整个 batch 的 `labels [B, L]` 拉平成 `[B*L]`，`-100` 位置全部不计 loss。

所以「长度不齐、轮次不齐」完全靠 **padding + `-100`** 兜底，不需要任何特殊对齐逻辑。

```
batch (B=2)，max_len=L:
seq1: [....u1....p1....u2....p2....]            labels: [-100..id..-100..id..]
seq2: [..u1..p1..] + [PAD PAD PAD ...]          labels: [-100..id..] + [-100 -100 ...]
                                                attn  : [1 1 1 ...]   + [0 0 0 ...]
```

---

## 5. 数据流示意

```mermaid
flowchart LR
    conv["整条对话 tokens [L]"] --> bb["Qwen2 backbone (causal)"]
    bb --> h["hidden [L, H]"]
    h --> head["score 头 (token 级)"]
    head --> logits["logits [L, C]"]
    labels["labels [L]: 决策位填 id, 其余 -100"] --> loss["CrossEntropy ignore_index=-100"]
    logits --> loss
```

---

## 6. 决策位置（decision position）怎么定

必须与 `prompt_utils.build_prompt` 的推理口径严格对齐，否则训练/推理 hidden 语义不一致，分类头不可复用。

当前方案一推理时，prompt 以 `add_generation_prompt=True` 结尾，即每个 user 之后接 `<|im_start|>assistant\n`，分类读「最后一个 token」的 hidden。

=> 方案二建议：**每个 user 轮次后面 `<|im_start|>assistant` 起始处的 token 作为该轮的决策位置**。

实现上需要在 tokenize 整条对话时，记录每个 user 轮次对应的 assistant 头 token 的下标 `p_i`，用于填 `labels[p_i] = label_id`。

> 注意：用整条 chat template 渲染时，assistant 内容（a1/a2…）也在序列里。决策位置应落在「user 结束、assistant 即将开始」的那个 token，不能落在 assistant 回复内容上。

---

## 7. 切换到方案二需要改动的清单

1. **模型加载** `train.py`
   - `AutoModelForSequenceClassification` -> `AutoModelForTokenClassification`
   - 同样传 `num_labels / id2label / label2id`。

2. **数据集** `dataset.py`
   - `IntentDataset.__getitem__`：不再展开成单轮，而是 tokenize 整条对话，返回
     `input_ids / attention_mask / labels[L]`（决策位填 id，其余 `-100`）。
   - 需要新增「定位每个 user 决策位置 token 下标」的逻辑（见第 6 节）。

3. **Collator** `dataset.py`
   - `IntentCollator`：`labels` 改为按 `[L]` padding，pad 值用 `-100`（不是类别 id）。

4. **数据展开** `sample_utils.py` / `expand_data.py`
   - 方案二不再需要 `expand_messages` 把对话拆成多条；保留旧函数即可，新增「整条 -> (input_ids, decision_positions, label_ids)」的构造函数。

5. **评估** `train.py::compute_metrics`
   - logits 形状变成 `[B, L, C]`，labels 变成 `[B, L]`。
   - 需先用 `labels != -100` 过滤出决策位置，再算 accuracy / macro_f1。

6. **导出 / 推理** `export_for_inference` 及 `infer_*.py`
   - token 分类头 `score` 现在是 `Linear(H, C, bias=True)`（注意 SequenceClassification 的 `score` 是 `bias=False`，TokenClassification 默认 **带 bias**，导出 classifier_head 时要一并保存 bias）。
   - 还多了一个 `dropout` 层（推理时 eval 模式自动关闭，可忽略权重）。
   - 推理仍是「单条 history + 当前 user」，取最后一个决策位 hidden 过 `score`，与方案一推理口径一致。

---

## 8. 关键坑位（实施时重点检查）

- **决策位置对齐**：训练填 label 的 token，必须和推理时读 hidden 的 token 是同一个相对位置，否则线下指标好、线上崩。这是方案二最容易出 bug 的地方，建议写单测：对同一条对话，分别用方案一（拆开）和方案二（整条）跑前向，比对每个决策位的 logits 是否一致（bf16 下允许微小误差）。
- **`score` 头差异**：SequenceClassification 的 `score` 无 bias；TokenClassification 的 `score` 有 bias，且多一层 dropout。导出/复用分类头时务必对齐。
- **截断**：整条对话更长，`max_length` 截断可能把靠后的 user 轮次决策位截掉；截断后要丢弃落在截断区外的决策位 label（或增大 `max_length`）。
- **类别不均衡**：整条对话里 `chat` 占比可能更高，决策位 loss 仍是逐位置平均，必要时对决策位做加权。

---

## 9. 何时启用

- 当前（train ~90 条）：**方案一足够**，无需切换。
- 触发切换的信号：单 epoch 训练时长成为迭代瓶颈、或对话平均轮次明显变长（O(N²) 浪费变大）、或语料规模上量级。
