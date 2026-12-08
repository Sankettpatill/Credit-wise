# CreditWise: end-to-end loan default prediction

## Run (Python 3.10+)
    python -m venv venv
    venv\Scripts\activate          # Mac/Linux: source venv/bin/activate
    pip install -r requirements-dev.txt
    python -m ml.train             # creates data/loans.csv and the saved model
    python app.py                  # http://127.0.0.1:5000
    python -m pytest -q

## ML pipeline
data (ml/data.py): generate or load, validate, engineer features
-> train (ml/train.py): six models, 5-fold CV grid search, cost-based threshold,
   test-set report, permutation importance, K-Means groups
-> save (artifacts/) -> serve (ml/predict.py, app.py)

## API
POST /api/predict, /api/score (JSON); POST /api/batch (CSV file);
GET /api/metrics, /health

## Deploy
Render: push to GitHub, then New > Blueprint (uses render.yaml).
Docker: docker build -t creditwise . && docker run -p 8000:8000 creditwise

## Use your own data
Replace data/loans.csv. Columns: age, income, existing_emi, loan_amount, rate,
tenure, employment_years, credit_score, late_payments, employment_type
(Salaried/Self-employed), home_ownership (Owned/Rented), defaulted (0/1).
Then run python -m ml.train again.

## Limits
Synthetic data and an illustrative score formula (not official CIBIL). No login
or rate limiting. Do not use for real lending decisions. Real lending use would
also need a fairness review (for example, of age as an input).
