# HealthRisk Reporter

Full-stack app that predicts 30-day hospital readmission risk and writes a weekly status report with Claude.

**Stack:** Python, FastAPI, SQLite, PyTorch, scikit-learn, NumPy, pandas, Claude API, Chart.js, Docker

## Run it
1. Download the UCI "Diabetes 130-US Hospitals" dataset and put `diabetic_data.csv` in `data/`
2. `pip install -r requirements.txt`
3. `python backend/train.py data/diabetic_data.csv`   (loads SQLite, trains the model)
4. `export ANTHROPIC_API_KEY=your_key`   (optional; without it a template report is used)
5. `uvicorn --app-dir backend app:app --reload` then open http://localhost:8000

Docker: `docker build -t healthrisk . && docker run -p 8000:8000 -v $(pwd)/data:/app/data -e ANTHROPIC_API_KEY healthrisk`

## Features
- SQL analytics: readmission rate by age, length of stay, prior visits
- PyTorch MLP compared against a logistic regression baseline (AUC, recall)
- Live risk prediction form
- Data health check (missing values, z-score outliers)
- AI weekly report from a reusable prompt template (summary, metrics, RAID-style risks, next steps)
