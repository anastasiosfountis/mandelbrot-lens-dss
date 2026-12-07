# Supplementary code S1: run guide

**Article:** A Mandelbrot lens on the friend–enemy distinction and boundary sensitivity in decision support systems

This package reproduces every number, table and figure in the revised manuscript.

## Contents

| File | Purpose |
|---|---|
| `fractal_dss_analysis.py` | Complete analysis script (Parts A, B, C and W) |
| `requirements.txt` | Python package versions used |
| `checksums.sha256` | SHA-256 checksums of the two input files |
| `results/results_A.json`, `results_B.json`, `results_C.json` | Machine-readable results produced by the script |
| `figures/` | Figure files as used in the manuscript (300 dpi) |

## 1. Environment

The analysis was run with Python 3.13 on Linux (2 CPU cores, 8 GB RAM).

```
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## 2. Data acquisition

Both datasets are public. Download the exact copies analysed and check them against the checksums:

```
mkdir data
curl -L -o data/dropout.csv \
  https://raw.githubusercontent.com/SinaShakoori/Student-Dropout-Prediction/76ccb0dc34a1883d4d58e0cb00c1cef4ea5c6132/dataset.csv
curl -L -o data/chatgpt_tweets.csv \
  https://raw.githubusercontent.com/Rohit-coder-py/Chatgpt-Sentiment-Analysis-Using-NLP/1782cd07c3ee6817356a8b6f7666ed2fe4286afe/data/file.csv
sha256sum -c checksums.sha256
```

- **Students.** "Predict Students' Dropout and Academic Success", from the UCI Machine Learning Repository (DOI 10.24432/C5MC89, CC BY 4.0). The copy analysed has 4,424 rows and 34 predictors plus `Target`. The current UCI release has two further grade variables; the script also runs on that release, which is semicolon-separated (the reader detects the separator automatically).
- **Tweets.** "ChatGPT sentiment analysis", from Kaggle (charunisa). The copy analysed has 219,294 rows with the columns `tweets` and `labels`.

## 3. Running

```
mkdir out
python fractal_dss_analysis.py A out                          # synthetic model, about 6 min
python fractal_dss_analysis.py B out data/dropout.csv         # students, about 3 min
python fractal_dss_analysis.py C out data/chatgpt_tweets.csv  # tweets, about 30-40 min
python fractal_dss_analysis.py W out                          # workflow diagram and risk-coverage figure (needs B and C)
```

All random seeds are fixed in the script:

| Seed | Used for |
|---|---|
| 20261021 | Synthetic sampling and E1 perturbations |
| 7 | E3 probes |
| 99 | E1b points |
| 1234 | E1b bootstrap |
| 0 | Cross-validation folds and models |
| 11 | Student perturbations |
| 13 | Word deletion in tweets |
| 3 | Deferral bootstrap |
| 5 | Example trajectories in the figures |

Timings are for 2 CPU cores.

## 4. Where each output appears in the manuscript

| Output | Manuscript |
|---|---|
| `results_A.json` | E1 (Tables 5, 6; Figure 3), DE and UE (Figure 4), E2 (Table 7; Figure 5), E3 (Table 8; Figure 6) |
| `results_B.json` | E4 (Table 9; Figures 7, 8), E5 (Table 10), E6, baselines (Table 12; Figure 10), sensitivity (Table 13) |
| `results_C.json` | E7 (Table 11; Figure 9), baselines (Table 12; Figure 10), sensitivity (Table 13) |
| `fig_escape_image.png` | Figure 2 |
| `fig_workflow.png` | Figure 1 |

## 5. Conventions

- **Escape time.** `escape_time` returns n*(c) in 1..N for an orbit that escapes within the budget N, and N + 1 for "not escaped". A point escaping exactly at iteration N is therefore excluded, and inclusion requires n*(c) > N, as in Eq (4).
- **Decision escape time.** T(x), Eq (15), is computed retrospectively from the full staged trajectory.
- **Numerical sensitivity.** Very slowly escaping points can change their escape time by a few iterations under different floating-point implementations. This affects a negligible share of points.
