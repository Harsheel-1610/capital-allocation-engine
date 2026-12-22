# 💎 Intelligent Capital Allocation & Purchase Recommendation Engine

A Streamlit app that helps you decide whether to buy something: **buy it outright, finance it with a safe EMI, wait 72 hours, or skip it**. It combines personal-finance math (time value of money, depreciation, opportunity cost) with an explainable machine-learning model.

> Built as an applied financial ML capstone. The full write-up is in [`academic_capstone_paper.md`](academic_capstone_paper.md).

---

## Features

- **4-step decision wizard**: Financial Baseline → Purchase Details → AI Verdict → 72-Hour Vault
- **Emergency fund check**: warns when a purchase would cut your safety buffer below 3–6 months of expenses
- **Random Forest recommender** (scikit-learn, ~87.6% accuracy on held-out data) with four outcomes:
  `Reject` · `Buy Outright` · `Save Up / Cooling-Off` · `Finance via Safe EMI`
- **Explainable AI**: SHAP waterfall charts show *why* the model made its call (in the "Geek Out" section)
- **True cost analysis**: 5-year present value, depreciation and resale value, and cost-per-use compared with a cheaper alternative
- **One-time vs. subscription**: compares a single purchase with a recurring cost over 5 years
- **Outright vs. EMI**: shows the opportunity cost of paying cash now versus paying in installments
- **Live market benchmark**: trailing 5-year return of S&P 500 / Euro Stoxx 50 / FTSE 100 / Nifty 50 via Yahoo Finance (falls back to defaults when offline)
- **Price scraper**: paste a product URL to auto-fill the name and price
- **3-tier behavioral vault** (SQLite): Active Quarantine · The Graveyard (money saved) · Approved Capital
- Multi-currency: `$`, `€`, `£`, `₹`

## Quick start

Requires **Python 3.12+**.

```bash
git clone https://github.com/Harsheel-1610/capital-allocation-engine.git
cd capital-allocation-engine

python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

The app opens at <http://localhost:8501>. On first launch it **trains the model automatically** (a few seconds) and saves it to `models/recommender_rf.joblib`, so you don't need a pre-trained file.

Try the **Scenario A / B / C** buttons on Step 1 to load example profiles.

## Project structure

```
├── app.py                    # Streamlit UI (4-step wizard + vault)
├── advisor.py                # Financial math: TVM, depreciation, EMI, buffers, opportunity cost
├── model_trainer.py          # Trains the Random Forest pipeline + SHAP explanations
├── data_generator.py         # Generates the synthetic training dataset
├── database.py               # SQLite storage for the 72-hour vault
├── scraper.py                # Product title/price extraction from URLs
├── synthetic_purchases.csv   # Training dataset (regenerated if missing)
├── models/                   # Trained model output (git-ignored)
├── tests/                    # Smoke tests (pytest + Streamlit AppTest)
└── academic_capstone_paper.md
```

## Retraining the model

```bash
python data_generator.py   # regenerate synthetic_purchases.csv
python model_trainer.py    # train, print metrics, save models/recommender_rf.joblib
```

## Running tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

GitHub Actions runs the same tests on every push and pull request (`.github/workflows/ci.yml`).

## Notes

- Vault data is stored locally in `wishlist.db`. It is git-ignored, so your personal entries are never committed.
- The model is trained on **synthetic** data and is meant for education and demonstration, not financial advice.

## License

Released under the [MIT License](LICENSE).
