# Phishield — Phase 1: Email Phishing Detection ML Model

**Phishield** is a beginner-friendly, traditional Machine Learning toolkit for detecting phishing emails.  
Phase 1 implements a complete, leak-free email classification pipeline using **Python** and **Scikit-learn** that runs on ordinary laptop hardware without deep learning, LLMs, or paid APIs.

---

## 1. What the Model Does

Given an email's text, the system:
1. Normalizes whitespace while preserving URLs, numbers, and punctuation.
2. Converts the text into numerical TF-IDF features (unigrams and bigrams).
3. Classifies the email as **Phishing** or **Legitimate** using a **Calibrated Linear SVM**.
4. Outputs a **confidence score** (Platt-scaled probability estimate).
5. Separately scans for **suspicious phrases** (e.g., *"verify your account"*, *"urgent action required"*) and provides a basic safety recommendation.

---

## 2. Project Structure

```text
Phishield/
├── data/
│   ├── email-dataset/
│   │   ├── Phishing_Email.csv                    # Core dataset (preserved, never modified)
│   │   └── cleaned_emails_v2.csv                 # Unified, deduplicated dataset with splits
│   ├── phishing-curated/
│   │   └── Nazario.csv                           # Additional real phishing emails
│   └── email-classification/
│       ├── full_dataset.csv                      # Short transactional emails (verify_code & updates)
│       ├── realistic_transactional_train_expanded.csv  # 240 diverse legitimate notifications (train)
│       ├── realistic_phishing_train_expanded.csv       # 240 diverse modern phishing emails (train)
│       └── realistic_benchmark_expanded.csv            # 200 unseen realistic emails (eval only)
├── models/
│   ├── email_phishing_model_final.pkl            # Promoted final model (used by CLI)
│   └── email_phishing_model_baseline.pkl         # Preserved previous baseline backup
├── notebooks/
│   └── email_model_training.ipynb                # Step-by-step training & evaluation notebook
├── reports/
│   ├── final_evaluation.csv                      # Per-test-slice evaluation metrics
│   ├── classification_report_final.txt
│   └── confusion_matrix_final.png
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py                     # Dataset cleaning, merging & leakage checks
│   ├── train_email_model.py                      # Pipeline training, evaluation & model saving
│   ├── evaluate_email_model.py                   # Metrics, plots & saved model inspection
│   ├── suspicious_indicators.py                  # Separate rule-based phrase detector
│   └── email_prediction.py                       # Interactive & CLI prediction program
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 3. Datasets & Preprocessing (`src/data_preprocessing.py`)

1. **`data/email-dataset/Phishing_Email.csv`:** Core real-world dataset (`18,650` raw rows → `17,513` unique non-empty emails after removing `16` `NaN` rows, `536` blank/`"empty"` placeholders, and `585` duplicates). Preserved with its exact `80/20` stratified split (`14,010` `train` / `3,503` `orig_test`, `random_state=42`).
2. **`data/phishing-curated/Nazario.csv` (`Phishing`):** `1,565` raw rows → `1,524` unique phishing emails (after removing `2` empty-body rows, `2` `FOLDER INTERNAL DATA` mbox artifacts, and duplicates) → `1,219` `train` / `305` `nazario_test`.
3. **`data/email-classification/full_dataset.csv` (`verify_code` + `updates` → `Legitimate`):** `4,494` rows → `3,903` verified transactional emails (after removing `224` `{...}` template-brace rows, `3` misleading entries, and duplicates) → `3,117` `train` / `786` `transactional_test`, split using `GroupShuffleSplit` on digit-masked `template_key`.
4. **Balanced Modern Transactional & Phishing Additions (`train` only):**
   - `realistic_transactional_train_expanded.csv` (`240` diverse legitimate notifications across OTP/2FA, password changes, login alerts, bank notifications, order confirmations, delivery updates, billing/payments, and subscription updates; `210` unique non-overlapping added to `train`).
   - `realistic_phishing_train_expanded.csv` (`240` diverse modern phishing lures covering the same 8 categories, added to `train`).
5. **Independent Realistic Benchmark (`eval` only, never used in training):**
   - `realistic_benchmark_expanded.csv`: `200` unseen emails (`100` Legitimate + `100` modern Phishing) with distinct brands and domains.

- **Combined Dataset (`cleaned_emails_v2.csv`):** `23,390` records (`18,796` `train`: `12,108` Legitimate, `6,688` Phishing; `4,594` untouched test across `orig_test`, `transactional_test`, and `nazario_test`) with **`0` train/test or benchmark text overlap**.

---

## 4. Model Architecture (`src/train_email_model.py`)

- **TF-IDF Vectorizer:** `lowercase=True`, `ngram_range=(1, 2)`, `max_features=30000`, `min_df=2`, `sublinear_tf=True`.
- **Classifier:** `CalibratedClassifierCV(LinearSVC(C=1.0, random_state=42, max_iter=2000), cv=3, method="sigmoid")` inside a Scikit-learn `Pipeline` so TF-IDF and calibration are fitted strictly on training data.

---

## 5. Final Evaluation Results (`reports/final_evaluation.csv`)

| Test Set | Samples | Accuracy | Precision | Recall | F1-Score | ROC-AUC | FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `orig_test` (preserved) | 3,503 | 0.9806 | 0.9890 | 0.9587 | 0.9736 | 0.9985 | 0.0064 |
| `transactional_test` (Legitimate) | 786 | 1.0000 | — | — | — | — | 0.0000 |
| `nazario_test` (Phishing) | 305 | 0.9836 | — | 0.9836 | — | — | — |
| `combined_test` (all untouched) | 4,594 | **0.9841** | **0.9911** | **0.9634** | **0.9770** | **0.9972** | **0.0047** |
| `realistic_benchmark` (unseen modern) | 200 | **0.9600** | **1.0000** | **0.9200** | **0.9583** | **0.9998** | **0.0000** |

> **Important:** Benchmark accuracy (`96.00%` on `realistic_benchmark`, `98.41%` on `combined_test`) measures performance on static test datasets and does **not** guarantee real-world phishing detection against novel or evolving attacks.

---

## 6. Installation & Usage

### Setup
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Reproduce Preprocessing & Training
```powershell
.\.venv\Scripts\python.exe -m src.data_preprocessing
.\.venv\Scripts\python.exe -m src.train_email_model
```

### Run Email Prediction CLI
Interactive mode (paste any email, type `END` on a new line):
```powershell
.\.venv\Scripts\python.exe -m src.email_prediction
```
Single-message CLI mode:
```powershell
.\.venv\Scripts\python.exe -m src.email_prediction --text "Urgent action required: verify your account now!"
```
Inspect saved model metadata:
```powershell
.\.venv\Scripts\python.exe -m src.evaluate_email_model
```

---

## 7. Known Limitations

- **Text-only analysis:** Inspects email body text only; does not verify sender domains, email headers, or SPF/DKIM/DMARC records.
- **Benchmark ≠ real-world performance:** Real-world attackers constantly invent new phrasing, attachments, and HTML/image tricks not present in static datasets.
- **No guarantee of detection:** Even with `92.00%` recall on the realistic benchmark, `8/100` subtle modern phishing emails were missed; always verify unexpected links or requests independently.
- **Confidence score ≠ certainty:** Confidence is a calibrated probability estimate based on training patterns, not proof of safety or maliciousness.
- **Suspicious indicators are heuristics:** Phrase matches from `src/suspicious_indicators.py` are independent clues and do not prove phishing on their own.
