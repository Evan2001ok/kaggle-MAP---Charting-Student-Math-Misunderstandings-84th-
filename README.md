# MAP – Charting Student Math Misunderstandings · 84th / 1,857 (Silver)

**English** | [简体中文](README.zh-CN.md)

My solution for the Kaggle competition [MAP – Charting Student Math Misunderstandings](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings) (Vanderbilt University & The Learning Agency, data from Eedi; Jul – Oct 2025).

**Approach in one line:** treat `Category:Misconception` as a single 65-class label, give the model an `is_correct` prior inferred from the training data, fine-tune encoder and decoder classifiers with 5-fold CV, and ensemble 5 models with an agreement-aware top-3 rule.

## The competition

- **Task:** a student answers a diagnostic multiple-choice math question and writes an explanation. Predict:
  1. whether the selected answer is correct (`True_` or `False_`);
  2. whether the explanation is correct, contains a misconception, or is neither;
  3. which specific misconception it contains, if any.
- **Data:** `train.csv` / `test.csv` with `QuestionId`, `QuestionText`, `MC_Answer`, `StudentExplanation`, `Category` and `Misconception` (the last two in train only). The re-run test set has about 16,000 rows.
- **Metric:** MAP@3. Up to 3 space-separated `Category:Misconception` predictions are allowed per row.

## EDA findings that shaped the model
- There are only 15 questions. Question 31772 alone accounts for 13% of rows, and 73% of `Misconception` values are NA.
- Questions with many rows also tend to have high misconception rates (31772: about 33%; 31778: about 35.6%). Question 33474 is rare but has a misconception rate of 38.3%.
- **Two design choices followed:**
  1. Combine `Category` and `Misconception` into **65 target classes**.
  2. Probing the leaderboard showed that the test set contains the same 15 questions. So I derive the **correct answer of each question** from the most frequent `True_*` answer in the training data and pass a `Correct? Yes/No` flag to the model. The model can then focus on judging the misconception.

## Pipeline

```
target = Category + ":" + Misconception (NA kept) ─► LabelEncoder (65 classes)
is_correct lookup from train ─► prompt:
    Question: … / Answer: … / Correct? Yes|No / Student Explanation: …
        ▼
5-fold StratifiedKFold on the label ─► encoder and decoder sequence classifiers (MAX_LEN 256, MAP@3 checkpointing)
        ▼
5-model ensemble: top-25 probabilities from each model ─► agreement-aware scoring ─► top-3
```

### Models
| Model | Setup | Score |
|---|---|---:|
| `jhu-clsp/ettin-encoder-1b` | `AutoModelForSequenceClassification`, bf16, lr 5e-5, wd 0.02, 6% warm-up, cosine, 3 epochs, 5 folds | CV 0.944 / LB 0.944 |
| Qwen3-1.7B + classification head | pad/eos set, `use_cache=False`, gradient checkpointing, LoRA optional (r=16), lr 5e-5, 2 epochs, 5 folds | CV 0.943 |
| Qwen3-4B, DeepSeek-Math-7B, Qwen3-8B, Hunyuan-7B (LoRA) | fine-tuned classifiers loaded from Kaggle datasets for the final ensemble | LB 0.943–0.945 |

Moving from a single 80/20 split to 5-fold CV helped the rare classes (CV +0.01, LB −0.001).

### Ensemble
For each candidate class:

```
score = 0.6 · Σ_m w_m · p_m(class)          # weighted probability
      + 0.3 · (#models voting class) / M     # agreement bonus
      + 0.1 · max_m w_m · p_m(class)         # confidence bonus
```

Weights are 1.0 for every model and 1.1 for Hunyuan. DeepSeek and Qwen3 run in parallel on the two GPUs, using threads.

## Files
- `kaggle_map_singlemodel.ipynb`: EDA notes, the `is_correct` feature, single-fold ettin training, the MAP@3 metric, the 5-fold encoder (CV 0.944) and the 5-fold decoder classifier (CV 0.943).
- `final-map-esamble.ipynb`: inference scripts for Qwen3-4B, DeepSeek-Math-7B with Qwen3-8B (in parallel), the 5-fold ettin model and Hunyuan-7B, followed by the agreement-aware ensemble.
