import json, os, sqlite3
from pathlib import Path
import numpy as np, pandas as pd, torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from model import FEATURES, build_model

ROOT = Path(__file__).resolve().parent.parent
DB, META, WEIGHTS = ROOT / "data" / "health.db", ROOT / "data" / "meta.json", ROOT / "data" / "model.pt"

app = FastAPI(title="HealthRisk Reporter")

def db():
    if not DB.exists():
        raise HTTPException(503, "Database missing. Run: python backend/train.py data/diabetic_data.csv")
    return sqlite3.connect(DB)

def load_model():
    if not (META.exists() and WEIGHTS.exists()):
        raise HTTPException(503, "Model missing. Run train.py first.")
    meta = json.loads(META.read_text())
    m = build_model(len(FEATURES))
    m.load_state_dict(torch.load(WEIGHTS))
    m.eval()
    return m, meta

class Patient(BaseModel):
    age: float = 65
    time_in_hospital: float = 4
    num_lab_procedures: float = 43
    num_procedures: float = 1
    num_medications: float = 16
    number_outpatient: float = 0
    number_emergency: float = 0
    number_inpatient: float = 0
    number_diagnoses: float = 7
    gender_male: float = 0
    med_changed: float = 0
    on_diabetes_med: float = 1

@app.get("/api/stats")
def stats():
    with db() as con:
        def q(sql):
            return [{"label": str(a), "n": n, "rate": round(r * 100, 2)} for a, n, r in con.execute(sql)]
        return {
            "by_age": q("SELECT age, COUNT(*), AVG(readmitted='<30') FROM encounters GROUP BY age ORDER BY age"),
            "by_stay": q("SELECT time_in_hospital, COUNT(*), AVG(readmitted='<30') FROM encounters GROUP BY time_in_hospital ORDER BY 1"),
            "by_prior_inpatient": q("SELECT MIN(number_inpatient,5), COUNT(*), AVG(readmitted='<30') FROM encounters GROUP BY 1 ORDER BY 1"),
        }

@app.get("/api/metrics")
def metrics():
    _, meta = load_model()
    return {k: v for k, v in meta.items() if k not in ("mean", "std")}

@app.post("/api/predict")
def predict(p: Patient):
    model, meta = load_model()
    x = np.array([[getattr(p, f) for f in FEATURES]], dtype="float32")
    x = (x - np.array(meta["mean"], dtype="float32")) / np.array(meta["std"], dtype="float32")
    with torch.no_grad():
        prob = torch.sigmoid(model(torch.tensor(x))).item()
    level = "LOW" if prob < 0.4 else "MEDIUM" if prob < 0.6 else "HIGH"
    return {"risk_score": round(prob, 3), "level": level}

@app.get("/api/health-check")
def health_check():
    with db() as con:
        df = pd.read_sql("SELECT * FROM encounters", con)
    issues = []
    for col, rate in df.isna().mean().items():
        if rate > 0.3:
            issues.append({"column": col, "check": "missing values", "value": f"{rate:.0%}",
                           "severity": "critical" if rate > 0.5 else "warning"})
    for col in ["time_in_hospital", "num_lab_procedures", "num_medications", "number_inpatient"]:
        z = (df[col] - df[col].mean()) / (df[col].std() + 1e-9)
        n_out = int((z.abs() > 4).sum())
        if n_out:
            issues.append({"column": col, "check": "outliers (|z|>4)", "value": str(n_out), "severity": "warning"})
    return {"rows": len(df), "issues": issues, "status": "OK" if not issues else "ATTENTION"}

TEMPLATE = """You are a healthcare analytics reporting assistant. Using ONLY the JSON data below,
write a weekly status report in exactly this markdown format, with no extra sections:

## Summary
(2-3 sentences)
## Key Metrics
(bullet list)
## Risks
(markdown table with columns: Risk | Impact | Mitigation)
## Next Steps
(3 bullets)

DATA:
{data}"""

def fallback_report(d):
    m, h = d["model"], d["data_quality"]
    return (f"## Summary\nModel trained on {m['n_rows']:,} encounters. Data quality status: {h['status']}.\n"
            f"## Key Metrics\n- PyTorch AUC: {m['pytorch_auc']:.3f}\n- Logistic regression AUC: {m['logreg_auc']:.3f}\n"
            f"- Recall: {m['pytorch_recall']:.3f}\n- Base readmission rate: {m['base_rate']:.1%}\n"
            f"## Risks\n| Risk | Impact | Mitigation |\n|---|---|---|\n"
            f"| {len(h['issues'])} data quality issues | Model drift | Review flagged columns |\n"
            f"## Next Steps\n- Review data issues\n- Retrain on new data\n- Add more features")

@app.post("/api/report")
def report():
    _, meta = load_model()
    data = {"model": {k: v for k, v in meta.items() if k not in ("mean", "std", "features")},
            "data_quality": health_check(), "stats": stats()}
    if not os.getenv("ANTHROPIC_API_KEY"):
        return {"source": "template (no ANTHROPIC_API_KEY set)", "report": fallback_report(data)}
    import anthropic
    msg = anthropic.Anthropic().messages.create(
        model="claude-sonnet-4-6", max_tokens=1000,
        messages=[{"role": "user", "content": TEMPLATE.format(data=json.dumps(data))}])
    return {"source": "claude", "report": msg.content[0].text}

app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True), name="frontend")
