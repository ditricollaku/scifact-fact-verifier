# Scientific Fact Verification with Evidence Retrieval (SciFact)

**NLP Final Project, Option 2: Fact Verification with Evidence Retrieval**  
Author: Ditri Çollaku · Course: Natural Language Processing (CentraleSupélec)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ditricollaku/scifact-fact-verifier/blob/main/notebooks/01-data-pipeline.ipynb)
[![Open in Hugging Face Spaces](https://huggingface.co/datasets/huggingface/badges/resolve/main/open-in-hf-spaces-md.svg)](https://huggingface.co/spaces/ditricollaku/scifact-claim-verifier)
[![Model on Hugging Face](https://huggingface.co/datasets/huggingface/badges/resolve/main/model-on-hf-md.svg)](https://huggingface.co/ditricollaku/scifact-deberta-verifier)

- **Try it live:** [SciFact Claim Verifier on Hugging Face Spaces](https://huggingface.co/spaces/ditricollaku/scifact-claim-verifier), no installation needed.
- **Reproduce the experiments:** open the [notebook in Google Colab](https://colab.research.google.com/github/ditricollaku/scifact-fact-verifier/blob/main/notebooks/01-data-pipeline.ipynb) (Runtime → Change runtime type → **T4 GPU**, then Run all).

<p align="center">
  <img src="docs/images/demo_verdict.png" alt="SciFact Claim Verifier demo: verdict and class probabilities" width="850">
</p>

---

## Overview

Scientific misinformation spreads faster than experts can check it. Automated fact-checking for science has to find the right papers among thousands, locate the exact sentences that bear on a claim, and decide whether those sentences support it, contradict it, or say nothing conclusive. We address this on **SciFact** (Wadden et al., 2020): 1,409 expert-written biomedical claims verified against a corpus of 5,183 paper abstracts.

We build a three-stage pipeline. **Stage 1** retrieves candidate abstracts with sparse (BM25), dense (`BAAI/bge-base-en-v1.5`) and hybrid (reciprocal rank fusion) retrieval; a validation sweep selects pure dense retrieval. **Stage 2** selects rationale sentences from the top-3 abstracts with a Cross-Encoder (`ms-marco-MiniLM-L-6-v2`) that we fine-tune on SciFact rationales. An off-the-shelf Cross-Encoder abstract reranker was tested and dropped because it degraded ranking. **Stage 3** verifies the claim against the top-2 evidence sentences with `DeBERTa-v3-base` (pre-trained on MNLI/FEVER/ANLI) fine-tuned on SciFact, using retrieved-context training copies and selector-mined hard negatives.

Every design choice was made on a validation split carved from the training claims; the labelled SciFact dev set (300 claims) is used only as the held-out test set. We compare against three verification baselines (TF-IDF + logistic regression, fine-tuned DistilBERT, zero-shot DeBERTa-NLI), run single-variable ablations of every stage, report McNemar tests and bootstrap confidence intervals, and categorise all 108 held-out errors.

The final system reaches **0.737 ± 0.012 Macro-F1** on the held-out test set (3 seeds), significantly better than all baselines (McNemar p ≤ 0.002). Two findings stand out: gold evidence only adds 1–3 F1 points, so the verifier, not retrieval, is the main bottleneck; and the model is often confidently wrong (47% of its errors have confidence ≥ 0.9).

### Results at a glance (held-out test, n = 300)

| Stage | Metric | Result |
|---|---|---|
| Retrieval (BGE-base) | R@3 / MRR@10 | 0.903 / 0.860 |
| Sentence selection (fine-tuned CE, top-3) | Evidence F1 / Hit@3 | 0.469 / 0.814 |
| Verification (DeBERTa-v3, 3 seeds) | Accuracy / Macro-F1 | 0.744 ± 0.014 / 0.737 ± 0.012 |
| SciFact-style abstract level | Label F1 / Label+Rationale F1 | 0.596 ± 0.015 / 0.517 ± 0.010 |

---

## Installation

**Prerequisites**
- Python 3.11+ (developed and tested with Python 3.13)
- Optional: CUDA GPU for training (developed on a Kaggle Tesla T4). The demo runs on CPU.
- ~3 GB of disk space for models, corpus and embeddings

**Setup**

```bash
git clone https://github.com/ditricollaku/scifact-fact-verifier.git
cd scifact-fact-verifier

# CPU-only machines: install the CPU build of PyTorch first (much smaller)
pip install torch --index-url https://download.pytorch.org/whl/cpu

pip install -r requirements.txt

# Download the trained models, corpus and precomputed embeddings from the Hugging Face Hub
python data/scripts/download_assets.py
```

**Run the notebook instead (no local setup):** the notebook detects Kaggle, Google Colab or a local Jupyter session automatically. In [Colab](https://colab.research.google.com/github/ditricollaku/scifact-fact-verifier/blob/main/notebooks/01-data-pipeline.ipynb), select a **T4 GPU** runtime, add a first cell with `!pip install -q rank-bm25 streamlit` (the two packages Colab does not pre-install), then run all cells. Run all stops at the Hugging Face upload cell in Part 7: that cell and the GitHub push cell use Kaggle secrets and are only needed by the authors to publish the models.

Trained models: [`ditricollaku/scifact-sentence-selector`](https://huggingface.co/ditricollaku/scifact-sentence-selector), [`ditricollaku/scifact-deberta-verifier`](https://huggingface.co/ditricollaku/scifact-deberta-verifier). Corpus assets: [`ditricollaku/scifact-fv-assets`](https://huggingface.co/datasets/ditricollaku/scifact-fv-assets).

---

## Dataset

- **Name / source:** SciFact (AllenAI), official release `https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz` (CC BY-NC 2.0).
- **Corpus:** 5,183 abstracts; 8.9 sentences and 215 words per abstract on average; 18.9% are structured abstracts (BACKGROUND / METHODS / RESULTS headers).
- **Splits:** `claims_test.jsonl` is unlabelled, so the labelled dev set is our held-out **test** set, and `claims_train.jsonl` is split 85/15 (stratified, seed 42) into train and validation.

| Split | Claims | SUPPORT | CONTRADICT | NOT_ENOUGH_INFO | Multi-doc claims |
|---|---|---|---|---|---|
| Train | 687 | 282 | 147 | 258 | 34 |
| Val | 122 | 50 | 26 | 46 | 3 |
| Test (SciFact dev) | 300 | 124 | 64 | 112 | 10 |

**Preprocessing:** strip titles and sentences, drop empty sentences, build `title. abstract` texts for retrieval, derive one claim-level label per claim (no claim has conflicting labels across abstracts), and assert no claim leakage across splits, valid gold document ids and in-range rationale indices.

**Download / rebuild:**

```bash
python -m src.preprocessing --config configs/config.yaml   # writes data/processed/*.parquet
```

---

## Model Architecture

| Stage | Component | Details |
|---|---|---|
| 1. Abstract retrieval | `BAAI/bge-base-en-v1.5` bi-encoder | L2-normalised 768-d embeddings, cosine similarity, BGE query instruction prefix, top-20 abstracts |
| 2. Evidence selection | `cross-encoder/ms-marco-MiniLM-L-6-v2`, **fine-tuned** | Binary relevance of `(claim, "title: sentence")` over all sentences of the top-3 abstracts. Trained on 6,686 pairs (877 gold rationale sentences; negatives = non-rationale sentences of gold abstracts + sentences of the top non-gold abstract), `BCEWithLogitsLoss` with capped positive weight |
| 3. Verification | `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`, **fine-tuned** | 3-way classification of `(evidence, claim)` with the top-2 selected sentences as evidence. Training data = gold rationales padded to 2 sentences + retrieved contexts that contain a gold sentence + 140 selector-mined hard `NOT_ENOUGH_INFO` negatives. Class-weighted cross-entropy, label smoothing 0.05 |

**Baselines:** BM25 retrieval, BM25 sentence scoring, off-the-shelf Cross-Encoder sentence scoring; verifiers TF-IDF + lexical overlap + logistic regression, fine-tuned DistilBERT, zero-shot DeBERTa-v3-NLI, and the "v1" fine-tuned DeBERTa without the v2 training data.

**Hyperparameter tuning** (all on validation):

| Choice | Values tried | Selected (criterion) |
|---|---|---|
| RRF weight `w_dense` | 0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0 | 1.0 = pure dense (Val MRR@10 0.882) |
| Abstract reranking | off / off-the-shelf CE | off (Val R@1 0.793 → 0.714 with CE) |
| Selector epochs | 1–4 | best epoch (Val Evidence F1@3 0.457) |
| Verifier evidence size `top_k` × learning rate | {2, 3} × {1e-5, 2e-5} | k = 2, lr = 2e-5 (Val Macro-F1 0.746) |
| Verifier seed | 42, 123, 2025 | all three reported; seed 2025 deployed (best Val Macro-F1 0.764) |

All final values live in [`configs/config.yaml`](configs/config.yaml).

---

## Training

```bash
# 1. Data
python -m src.preprocessing --config configs/config.yaml

# 2. Sentence selector + verifier (GPU recommended; about 10–20 min on a T4)
python -m src.training --config configs/config.yaml --stage all

# or one stage at a time
python -m src.training --config configs/config.yaml --stage selector
python -m src.training --config configs/config.yaml --stage verifier
```

The full experimental pipeline (all baselines, sweeps, seeds, ablations and error analysis) is in [`notebooks/01-data-pipeline.ipynb`](notebooks/01-data-pipeline.ipynb).

---

## Evaluation

**Metrics and why**
- *Retrieval:* Recall@k and MRR@10 on claims with gold abstracts. Recall@3 matters most because Stage 2 only reads the top-3 abstracts.
- *Evidence selection:* sentence-level Evidence Precision / Recall / F1@k and Hit@k (at least one gold sentence retrieved), so retrieval quality is measured separately from verification.
- *Verification:* Accuracy and **Macro-F1** (classes are imbalanced, and CONTRADICT is the rarest); a FEVER-style **Strict Score** (correct verdict *and* at least one gold sentence in the evidence); SciFact-style abstract-level F1 (approximation: one predicted abstract per claim).
- *Significance:* exact McNemar tests on paired test predictions and 95% bootstrap confidence intervals (B = 2,000).

**Retrieval (test)**

| Method | R@1 | R@3 | R@5 | R@10 | MRR@10 |
|---|---|---|---|---|---|
| BM25 | 0.686 | 0.824 | 0.879 | 0.921 | 0.782 |
| **BGE-base (dense)** | **0.771** | **0.903** | **0.943** | **0.962** | **0.860** |
| BGE + off-the-shelf CE rerank | 0.755 | 0.899 | 0.931 | 0.954 | 0.849 |

**Evidence selection (test, top-3 sentences from the BGE top-3 abstracts)**

| Selector | Precision | Recall | F1 | Hit@3 |
|---|---|---|---|---|
| BM25 sentences | 0.270 | 0.415 | 0.327 | 0.665 |
| Off-the-shelf Cross-Encoder | 0.340 | 0.525 | 0.413 | 0.793 |
| **Fine-tuned Cross-Encoder** | **0.387** | **0.596** | **0.469** | **0.814** |

**Verification (test)**

| Verifier | Accuracy | Macro-F1 | Strict Score | McNemar p (vs. final) |
|---|---|---|---|---|
| TF-IDF + LogReg | 0.533 | 0.475 | 0.493 | 1.4e-8 |
| DistilBERT (fine-tuned) | 0.440 | 0.433 | 0.397 | 5.2e-15 |
| DeBERTa-v3-NLI (zero-shot) | 0.650 | 0.645 | 0.613 | 1.6e-3 |
| DeBERTa-v3-NLI v1 (fine-tuned) | 0.723 | 0.719 | 0.667 | 0.62 (n.s.) |
| **DeBERTa-v3-NLI v2 (final, 3 seeds)** | **0.744 ± 0.014** | **0.737 ± 0.012** | **0.672 ± 0.020** | n/a |

Deployed checkpoint (seed 2025): Macro-F1 0.729, 95% bootstrap CI [0.674, 0.779].

**Single-variable ablations (change in Macro-F1 vs. the final pipeline)**

| Change | Val | Test |
|---|---|---|
| BM25 instead of dense retrieval | −0.034 | −0.013 |
| Hybrid RRF (w_dense = 0.7) | −0.013 | +0.015 |
| Off-the-shelf instead of fine-tuned selector | −0.017 | −0.011 |
| BM25 sentence selection | −0.083 | −0.062 |
| Top-1 evidence sentence | −0.060 | −0.031 |
| Top-3 evidence sentences | +0.003 | −0.006 |
| Top-5 evidence sentences | −0.004 | −0.038 |
| Full top-1 abstract* | −0.066 | −0.029 |
| Oracle gold evidence* (upper bound) | +0.026 | +0.013 |

\* input format differs from training (inference-only control).

**Analysis**
- Sentence selection matters most: replacing the fine-tuned selector with BM25 costs 6–8 F1 points, more than any retrieval change.
- Gold evidence adds only 1–3 points, so most remaining errors are reasoning errors of the verifier rather than retrieval misses.
- The v2 training recipe is not significantly better than v1 (p = 0.62); the measurable gains come from Stage 2.
- **Error analysis** (108 errors over 422 held-out claims): hallucinated SUPPORT on NEI claims 23%, sentence-extraction misses 19%, over-cautious NEI 18%, SUPPORT/CONTRADICT polarity flips 14%, abstract retrieval misses 14%, hallucinated CONTRADICT 12%. Keyword-based linguistic tags (negation, numbers, hedging, scope, causality) are not over-represented among errors (all Fisher p > 0.09).
- **Calibration:** the error rate falls from 57% (confidence < 0.6) to 17% (≥ 0.9), but 47% of all errors are made with confidence ≥ 0.9.

---

## Demo

**Live demo:** https://huggingface.co/spaces/ditricollaku/scifact-claim-verifier (free CPU hardware; if the Space has been asleep, the first load takes about a minute).

Run it locally:

```bash
streamlit run app.py
# then open http://localhost:8501
```

| Verdict and class probabilities | Evidence and highlighted abstracts |
|---|---|
| <img src="docs/images/demo_verdict.png" alt="Verdict, confidence and class probabilities" width="420"> | <img src="docs/images/demo_evidence.png" alt="Selected evidence sentences and highlighted retrieved abstract" width="420"> |

<p align="center">
  <img src="docs/images/demo_performance.png" alt="Per-stage latency and model sizes" width="700"><br>
  <em>Performance panel: per-stage latency and model sizes on the Hugging Face Space (CPU).</em>
</p>

Features: free-text claim input with example claims; real-time verdict; class-probability bars and a low-confidence warning; the evidence sentences with their selector probabilities; the retrieved abstracts with evidence highlighted in green and other top candidates in yellow; per-stage latency and model sizes; friendly errors for empty, too-short or too-long input. On a T4 GPU one claim takes ~0.7 s end-to-end; on the free CPU Space it takes ~1–1.5 s, mostly sentence selection.

---

## Docker

```bash
docker build -t nlp-project .
docker run -p 8501:8501 nlp-project
# then open http://localhost:8501
```

The image is CPU-only and runs as a non-root user. The build downloads the models, corpus and embeddings from the Hugging Face Hub, and the app then runs fully offline (`HF_HUB_OFFLINE=1`), so the container needs no further setup. The [live demo](https://huggingface.co/spaces/ditricollaku/scifact-claim-verifier) is built from this same Dockerfile, which confirms that it builds and runs. Tested with Docker Desktop on macOS: the image builds in about 6 minutes and the app runs at http://localhost:8501.

---

## Testing

```bash
python -m pytest tests -q
```

Unit tests cover preprocessing and integrity checks, BM25/RRF retrieval, model forward passes (tiny offline models), evaluation metrics and significance tests, input validation, and, when `models/` is populated, integration tests on the trained checkpoints.

---

## Project Structure

```
scifact-fact-verifier/
├── app.py                      # Streamlit demo
├── Dockerfile                  # CPU image, also used by the Hugging Face Space
├── requirements.txt            # pinned (training environment)
├── requirements-docker.txt     # CPU demo image (PyTorch installed separately)
├── configs/
│   └── config.yaml             # all final hyperparameters + Hub repo ids
├── data/
│   ├── raw/                    # SciFact release (downloaded)
│   ├── processed/              # Parquet tables, BGE embeddings (downloaded/generated)
│   └── scripts/
│       └── download_assets.py  # fetch models + corpus assets from the HF Hub
├── models/
│   ├── baseline.py             # BM25, BM25 sentence scorer, TF-IDF + LogReg
│   ├── advanced.py             # dense retriever, RRF, sentence selector, verifier
│   └── utils.py
├── src/
│   ├── preprocessing.py
│   ├── training.py
│   ├── evaluation.py
│   └── inference.py            # FactVerificationPipeline
├── docs/
│   └── images/                 # demo screenshots
├── notebooks/
│   └── 01-data-pipeline.ipynb  # full experiments (Kaggle / Colab / local)
├── reports/                    # figures and CSV results
├── tests/
│   └── test_model.py
└── report.pdf
```

---

## Future Work

- **Calibration:** temperature scaling or abstention on low-confidence predictions, given that 47% of errors are high-confidence.
- **Multi-document reasoning:** the system gives one verdict per claim from the top-2 sentences; per-abstract verdicts with aggregation (as in MultiVerS) would handle multi-hop claims, which are too rare in SciFact (13 held-out claims) to evaluate reliably.
- **Cross-fitted sentence selector:** train the selector on k−1 folds so that verifier training evidence has the same noise as test-time evidence.
- **Domain encoders and larger verifiers:** PubMedBERT/BioLinkBERT-based selectors and DeBERTa-v3-large.
- **Official SciFact evaluation:** export predictions in the official format and run the AllenAI evaluator.

---

## References

1. Wadden, D., et al. (2020). *Fact or Fiction: Verifying Scientific Claims.* EMNLP.
2. Wadden, D., et al. (2022). *MultiVerS: Improving Scientific Claim Verification with Weak Supervision and Full-Document Context.* Findings of NAACL.
3. Thorne, J., et al. (2018). *FEVER: a Large-scale Dataset for Fact Extraction and VERification.* NAACL.
4. Robertson, S., & Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond.* Foundations and Trends in Information Retrieval.
5. Xiao, S., et al. (2024). *C-Pack: Packed Resources For General Chinese Embeddings* (BGE models). SIGIR.
6. Reimers, N., & Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.* EMNLP.
7. Nogueira, R., & Cho, K. (2019). *Passage Re-ranking with BERT.* arXiv:1901.04085.
8. Wang, W., et al. (2020). *MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers.* NeurIPS.
9. He, P., Gao, J., & Chen, W. (2023). *DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing.* ICLR.
10. Cormack, G. V., Clarke, C. L. A., & Büttcher, S. (2009). *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods.* SIGIR.
11. Nie, Y., et al. (2020). *Adversarial NLI: A New Benchmark for Natural Language Understanding.* ACL.
12. Dror, R., et al. (2018). *The Hitchhiker's Guide to Testing Statistical Significance in Natural Language Processing.* ACL.
13. Guo, C., et al. (2017). *On Calibration of Modern Neural Networks.* ICML.
