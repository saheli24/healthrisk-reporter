"""Usage: python backend/train.py data/diabetic_data.csv"""
import json, sqlite3, sys
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, recall_score
from sklearn.model_selection import train_test_split
from model import FEATURES, build_model

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

def prep(df):
    d = pd.DataFrame(index=df.index)
    d["age"] = df["age"].str.extract(r"\[(\d+)-(\d+)\)").astype(float).mean(axis=1)
    for c in ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
              "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"]:
        d[c] = df[c].astype(float)
    d["gender_male"] = (df["gender"] == "Male").astype(float)
    d["med_changed"] = (df["change"] == "Ch").astype(float)
    d["on_diabetes_med"] = (df["diabetesMed"] == "Yes").astype(float)
    return d[FEATURES].fillna(0)

def main(csv_path):
    df = pd.read_csv(csv_path, na_values="?")
    print(f"Loaded {len(df)} rows")
    with sqlite3.connect(DATA / "health.db") as con:
        df.to_sql("encounters", con, if_exists="replace", index=False)
    X = prep(df).values.astype("float32")
    y = (df["readmitted"] == "<30").astype(int).values
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd

    lr = LogisticRegression(max_iter=1000, class_weight="balanced").fit(Xtr, ytr)
    lr_auc = roc_auc_score(yte, lr.predict_proba(Xte)[:, 1])

    torch.manual_seed(42)
    model = build_model(len(FEATURES))
    pos_w = torch.tensor((ytr == 0).sum() / (ytr == 1).sum(), dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    Xt = torch.tensor(Xtr, dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.float32).unsqueeze(1)
    for epoch in range(15):
        model.train()
        perm = torch.randperm(len(Xt))
        total = 0.0
        for i in range(0, len(Xt), 512):
            idx = perm[i:i + 512]
            opt.zero_grad()
            loss = loss_fn(model(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        print(f"epoch {epoch + 1} loss {total / len(Xt):.4f}")

    model.eval()
    with torch.no_grad():
        p = torch.sigmoid(model(torch.tensor(Xte, dtype=torch.float32))).numpy().ravel()
    meta = {
        "features": FEATURES, "mean": mu.tolist(), "std": sd.tolist(),
        "n_rows": int(len(df)), "base_rate": float(y.mean()),
        "pytorch_auc": float(roc_auc_score(yte, p)),
        "pytorch_recall": float(recall_score(yte, p > 0.5)),
        "logreg_auc": float(lr_auc),
    }
    torch.save(model.state_dict(), DATA / "model.pt")
    (DATA / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: v for k, v in meta.items() if k not in ("mean", "std")}, indent=2))

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(DATA / "diabetic_data.csv"))
