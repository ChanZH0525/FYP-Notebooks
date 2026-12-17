# FYP Notebooks — Malaysian Job Salary & Range Prediction

Jupyter notebooks for data cleaning, baseline modeling, multimodal fusion, end-to-end Transformer fine-tuning, and TreeSHAP explainability for Malaysian job salary prediction (`salary_mid` and `salary_width` in MYR).

## Notebooks

| Notebook | Purpose |
| :--- | :--- |
| `FYP_Cleaning_&_Preprocessing.ipynb` | Raw dataset cleaning (69,024 rows), deduplication, English filtering, monthly salary normalization, outlier filtering, and embedded-salary audit. |
| `xgboost_multiseed.ipynb` | Tabular + title TF-IDF XGBoost baseline evaluated across seeds `42`, `49`, `56`. |
| `bertFusion_multiseed.ipynb` | Multimodal XGBoost fusion with `bert-base-cased` mean-pooled description embeddings across seeds `42`, `49`, `56`. |
| `jobbertFusion_multiseed.ipynb` | Multimodal XGBoost fusion with `jjzha/jobbert-base-cased` mean-pooled embeddings across seeds `42`, `49`, `56`; exports the deployed model (`seed=49`). |
| `mean_pooling_bert_multiseed.ipynb` | End-to-end fine-tuned `bert-base-cased` with mean pooling and dual `[log_mid, log_width]` regression head across seeds `42`, `49`, `56`. |
| `mean_pooling_jobbert_multiseed.ipynb` | End-to-end fine-tuned `jjzha/jobbert-base-cased` with mean pooling and dual `[log_mid, log_width]` regression head across seeds `42`, `49`, `56`. |

## Datasets

| File | Description |
| :--- | :--- |
| `jobstreet_all_job_dataset kaggle.csv` | Raw Kaggle JobStreet dataset (69,024 rows, 11 columns); input to `FYP_Cleaning_&_Preprocessing.ipynb`. |
| `df_labeled_cleaned_with_exp.csv` | Cleaned, salary-labeled dataset with extracted experience features (28,960 rows, 20 columns); input to all modeling notebooks. |

## Experimental Setup

- **Environment:** Designed for Google Colab (`/content/` dataset paths, GPU required for Transformer embedding extraction and fine-tuning).
- **Input Dataset:** Modeling notebooks load `df_labeled_cleaned_with_exp.csv` filtered to `salary_mid <= RM 20,000`.
- **Targets:** `log1p(salary_mid)` and `log1p(salary_width)` (inverted with `expm1` for evaluation).
- **Temporal Split:**
  - **Train:** `2024-01-01` to `2024-05-31`
  - **Validation:** `2024-06-01` to `2024-06-30`
  - **Test:** `2025-01-01` onward
