# MAP – Charting Student Math Misunderstandings · 第 84 名 / 1,857（银牌）

[English](README.md) | **简体中文**

这是我在 Kaggle 比赛 [MAP – Charting Student Math Misunderstandings](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings)（主办方范德堡大学和 The Learning Agency，数据来自 Eedi；2025 年 7 月至 10 月）中的解决方案。

**一句话思路**：把 `Category:Misconception` 当作一个 65 类的标签；从训练数据推断每道题的正确答案，作为 `is_correct` 先验输入模型；用 5 折交叉验证微调 encoder 和 decoder 分类器；最后用考虑模型一致性的 top-3 规则集成 5 个模型。

## 比赛简介

- **任务**：学生回答一道数学诊断选择题，并写下自己的解释。需要预测：
  1. 所选答案是否正确（`True_` 或 `False_`）；
  2. 解释是正确的、含有误解，还是两者都不是；
  3. 如果含有误解，具体是哪一种。
- **数据**：`train.csv` / `test.csv`，字段有 `QuestionId`、`QuestionText`、`MC_Answer`、`StudentExplanation`、`Category`、`Misconception`（后两个只在训练集中提供）。复评时的测试集约 16,000 行。
- **评估指标**：MAP@3。每行最多提交 3 个用空格分隔的 `Category:Misconception` 预测。

## 影响建模的 EDA 发现
- 训练集里一共只有 15 道题。题号 31772 一道题就占 13% 的数据；`Misconception` 有 73% 是 NA。
- 数据多的题，误解率往往也高（31772 约 33%，31778 约 35.6%）。33474 数据少，但误解率高达 38.3%。
- **由此得出两个设计决定**：
  1. 把 `Category` 和 `Misconception` 合并成 **65 个目标类别**。
  2. 通过探测排行榜，发现测试集用的也是这 15 道题。于是用训练集里每道题出现最多的 `True_*` 答案作为**该题的正确答案**，给模型输入 `Correct? Yes/No` 标记，让模型把注意力集中在判断误解上。

## 流程

```
target = Category + ":" + Misconception（保留 NA）─► LabelEncoder（65 类）
用训练集推断 is_correct ─► 输入模板：
    Question: … / Answer: … / Correct? Yes|No / Student Explanation: …
        ▼
按标签做 5 折 StratifiedKFold ─► encoder 和 decoder 序列分类器（MAX_LEN 256，按 MAP@3 保存最佳 checkpoint）
        ▼
5 模型集成：每个模型取 top-25 概率 ─► 考虑一致性的打分 ─► 取 top-3
```

### 模型
| 模型 | 设置 | 分数 |
|---|---|---:|
| `jhu-clsp/ettin-encoder-1b` | `AutoModelForSequenceClassification`，bf16，lr 5e-5，wd 0.02，warmup 6%，cosine，3 个 epoch，5 折 | CV 0.944 / LB 0.944 |
| Qwen3-1.7B + 分类头 | 设置 pad/eos，`use_cache=False`，梯度检查点，LoRA 可选（r=16），lr 5e-5，2 个 epoch，5 折 | CV 0.943 |
| Qwen3-4B、DeepSeek-Math-7B、Qwen3-8B、Hunyuan-7B（LoRA） | 从 Kaggle 数据集加载已微调的分类器，用于最终集成 | LB 0.943–0.945 |

从单次 80/20 划分改为 5 折交叉验证，对稀有类别有帮助（CV +0.01，LB −0.001）。

### 集成方式
对每个候选类别打分：

```
score = 0.6 · Σ_m w_m · p_m(class)          # 加权概率
      + 0.3 · (给出该类的模型数) / M          # 一致性奖励
      + 0.1 · max_m w_m · p_m(class)         # 置信度奖励
```

Hunyuan 的权重为 1.1，其余模型都是 1.0。DeepSeek 和 Qwen3 用多线程在两张 GPU 上并行推理。

## 文件说明
- `kaggle_map_singlemodel.ipynb`：EDA 记录、`is_correct` 特征、单折 ettin 训练、MAP@3 指标、5 折 encoder（CV 0.944）和 5 折 decoder 分类器（CV 0.943）。
- `final-map-esamble.ipynb`：Qwen3-4B、DeepSeek-Math-7B 与 Qwen3-8B（并行）、5 折 ettin、Hunyuan-7B 的推理脚本，以及考虑一致性的集成。
