# Emotion classification on Reddit comments (GoEmotions)

ESILV – Machine Learning project 2026-2027, Team member : PERKINS Luca, De GENTILE Océane, SAAID Myriam, NORAT Faizan.

Multi-label classification of short English Reddit comments into 27 emotions + neutral, using the GoEmotions dataset (Demszky et al., 2020, simplified version: 43,410 train / 5,426 validation / 5,427 test).

## Setup

Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Data

The GoEmotions simplified splits are downloaded automatically with `datasets.load_dataset("google-research-datasets/go_emotions", "simplified")`. No manual download is needed.

`01_eda_simple.ipynb` cleans the splits (emojis converted to text, repeated letters shortened, duplicates removed, labels at 28 / Ekman / sentiment level) and saves them to `data/processed/` (`train.parquet`, `validation.parquet`, `test.parquet`). The modelling notebooks read these files, so run `01` once first. `data/` is not committed.

## How to run

Run the notebooks from the `notebooks/` folder. All paths are relative to the project root. Run `01` first: it creates `data/processed/`, which every other notebook reads. The saved model outputs in `results/` are committed, so any later notebook can also be run on its own. The table follows the order in which the results were produced.

| Notebook | Module | Content | Outputs |
|---|---|---|---|
| `00_data_check.ipynb` | 1 | Loading sanity check | – |
| `01_eda_simple.ipynb` | 1 | EDA and data preparation (cleaning, duplicates, three label levels) | `results/eda_simple/`, `data/processed/` |
| `02_evaluation_tools.ipynb` | 4 | Checks of the shared metrics in `src/evaluation.py` | – |
| `03_baseline.ipynb` | 2 | Trivial references, TF-IDF + logistic regression / SVM, AutoML grid search, cross-fitted thresholds | `results/baselines/` |
| `04_transformer.ipynb` | 3 | Transformer pipeline checks: tokenizer, token length, smoke test | `results/transformer/` |
| `06_transformer_training.ipynb` | 3 | DistilBERT fine-tuning, 3 seeds, weighted loss | `results/transformer/` |
| `05_ensembles.ipynb` | 2 | Grid search on trees, soft voting, bagging, stacking, transformer + classical models | `results/ensembles/` |
| `07_error_analysis.ipynb` | 1 | False positives and negatives, confusions, qualitative analysis of 50 comments | `results/error_analysis/` |
| `08_feature_selection.ipynb` | 1 | Chi-square feature selection on the baseline | `results/feature_selection/` |
| `09_evaluation.ipynb` | 4 | The four main models on validation: three levels, calibration, robustness suite | `results/evaluation/` |
| `10_final_test_evaluation.ipynb` | 2 | Single final evaluation on the test set | `results/final_test/` |

Notebooks `03` and `05` take about 5 and 10 minutes on a laptop. Notebooks `04` and `06` run on Google Colab with a GPU (Runtime > Change runtime type > T4 GPU), with the extra packages of `requirements-colab.txt`. Upload `data/processed/` to Colab first. Notebook `05` section 8 reads the transformer outputs saved by `06`.

## Structure

```
├── requirements.txt          pinned dependencies
├── requirements-colab.txt    extra pinned dependencies for the transformer notebooks (Colab)
├── src/                      shared evaluation functions and robustness suite
├── notebooks/                analysis and modelling notebooks
├── results/                  figures, tables and model outputs produced by the notebooks
├── report/                   ML_Perkins-Norat-Saaid-deGentile.pdf, LaTeX sources in report/latex/
├── archive/                  weekly reports (history, not part of the submission)
└── ai_governance/
    ├── CONTRIBUTIONS.md      ownership matrix
    ├── PROMPT_LOG.md         4–6 documented AI interactions
    └── AI_AUDIT.md           ≥ 4 flaws caught in AI outputs
```
