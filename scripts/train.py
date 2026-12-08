# Train the scenario B and C models used by the Streamlit app and write models/ and reports/ artifacts.
#
# Usage: uv run python scripts/train.py [path/to/PhiUSIIL_Phishing_URL_Dataset.csv]

import io
import json
import platform
import random
import sys
import time
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from phishguard.features import (B_FEATURES, BRANDS, C_FEATURES, extract_features,
                                 make_homograph, matrix_columns, to_matrix)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "PhiUSIIL_Phishing_URL_Dataset.csv"
UCI_ZIP = "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"
INDONESIAN_BRANDS = {"bca", "klikbca", "bri", "mandiri", "bankmandiri", "bni", "btn", "dana", "ovo",
                     "gopay", "gojek", "shopee", "tokopedia", "bukalapak", "blibli", "traveloka",
                     "pegadaian", "bpjs", "telkomsel", "pln", "jenius", "jago"}
LEGIT_IDN = ["münchen.de", "bücher.de", "köln.de", "президент.рф", "яндекс.рф"]


def load(path: Path) -> pd.DataFrame:
    if not path.exists():
        print("Dataset tidak ditemukan, mengunduh dari UCI...")
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(UCI_ZIP, timeout=120) as resp:
            with zipfile.ZipFile(io.BytesIO(resp.read())) as z:
                name = next(n for n in z.namelist() if n.endswith(".csv"))
                path.write_bytes(z.read(name))
    return pd.read_csv(path, encoding="utf-8-sig")


def eda_summary(df: pd.DataFrame) -> dict:
    legit, phish = df[df.label == 1], df[df.label == 0]

    def share(frame, mask):
        return round(float(mask(frame).mean()) * 100, 1)

    def has_path(urls):
        return urls.str.split("://", n=1).str[1].str.rstrip("/").str.contains("/", regex=False)

    checks = {
        "Diawali https://www.": lambda f: f.URL.str.startswith("https://www."),
        "Memakai HTTPS": lambda f: f.IsHTTPS == 1,
        "Punya path setelah domain": lambda f: has_path(f.URL),
        "URLSimilarityIndex = 100": lambda f: f.URLSimilarityIndex == 100,
        "Halaman tanpa judul": lambda f: f.HasTitle == 0,
    }
    rule = ((df.IsHTTPS == 1) & df.URL.str.contains("://www.", regex=False) & (df.URLSimilarityIndex == 100)).astype(int)
    return {
        "rows": int(len(df)),
        "legit": int(len(legit)),
        "phishing": int(len(phish)),
        "duplicates": int(df.URL.duplicated().sum()),
        "punycode_urls": int(df.URL.str.contains("xn--", regex=False).sum()),
        "rule_accuracy": round(float((rule == df.label).mean()) * 100, 2),
        "format": [{"ciri": k, "sah": share(legit, f), "phishing": share(phish, f)} for k, f in checks.items()],
        "top_tld": {
            "sah": legit.TLD.value_counts().head(10).to_dict(),
            "phishing": phish.TLD.value_counts().head(10).to_dict(),
        },
    }


def scores(y, prob, threshold=0.5) -> dict:
    pred = (prob >= threshold).astype(int)
    return {
        "precision": round(precision_score(y, pred, zero_division=0), 4),
        "recall": round(recall_score(y, pred, zero_division=0), 4),
        "f1": round(f1_score(y, pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y, prob), 4),
        "pr_auc": round(average_precision_score(y, prob), 4),
        "accuracy": round(accuracy_score(y, pred), 4),
    }


def fpr_threshold(y_val, prob_val, max_fpr=0.01) -> float:
    # Lowest threshold whose false-positive rate on legit validation rows stays under max_fpr.
    legit = np.sort(prob_val[y_val == 0])
    idx = int(np.ceil(len(legit) * (1 - max_fpr))) - 1
    return float(min(max(legit[idx] + 1e-6, 0.5), 0.999))


def main() -> None:
    t0 = time.time()
    df = load(Path(sys.argv[1]) if len(sys.argv) > 1 else DATA)
    eda = eda_summary(df)
    df = df.drop_duplicates("URL").reset_index(drop=True)
    y = (1 - df.label).to_numpy()  # 1 = phishing from here on

    print(f"Menghitung fitur untuk {len(df):,} URL...")
    rows = [extract_features(u) for u in df.URL]
    groups = [r["registered_domain"] for r in rows]

    outer = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    train_idx, rest = next(outer.split(rows, y, groups))
    inner = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    val_rel, test_rel = next(inner.split(rest, y[rest], [groups[i] for i in rest]))
    val_idx, test_idx = rest[val_rel], rest[test_rel]

    tld_vocab = [t for t, _ in Counter(rows[i]["tld"] for i in train_idx).most_common(30)]

    rng = random.Random(42)
    legit_test_hosts = [rows[i]["host"] for i in test_idx if y[i] == 0]
    brand_hosts = [f"{b}.co.id" if b in INDONESIAN_BRANDS else f"{b}.com" for b in BRANDS]
    homograph_hosts = [h for h in (make_homograph(x, rng) for x in brand_hosts + legit_test_hosts[:3000]) if h]
    homograph_rows = [extract_features(h) for h in homograph_hosts]
    idn_rows = [extract_features(h) for h in LEGIT_IDN]

    # Scenario A: the original 50 numeric columns, shortcuts included.
    raw_cols = [c for c in df.select_dtypes("number").columns if c != "label"]
    raw = df[raw_cols].to_numpy(dtype=np.float32)
    xgb_a = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, tree_method="hist", n_jobs=-1)
    xgb_a.fit(raw[train_idx], y[train_idx])
    results = [{"scenario": "A", "model": "XGBoost (fitur asli)",
                **scores(y[test_idx], xgb_a.predict_proba(raw[test_idx])[:, 1]),
                "homograph_miss_rate": None, "idn_false_alarm": None}]

    artifact = {"version": 1, "tld_vocab": tld_vocab, "scenarios": {}}
    thresholds = {}
    for scenario, feats in (("B", B_FEATURES), ("C", C_FEATURES)):
        X = to_matrix(rows, feats, tld_vocab)
        X_h = to_matrix(homograph_rows, feats, tld_vocab)
        X_i = to_matrix(idn_rows, feats, tld_vocab)
        models = {
            "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
            "Random Forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=42),
            "XGBoost": XGBClassifier(n_estimators=400, max_depth=7, learning_rate=0.1, subsample=0.9,
                                     colsample_bytree=0.9, tree_method="hist", n_jobs=-1, random_state=42),
        }
        for name, model in models.items():
            model.fit(X[train_idx], y[train_idx])
            prob = model.predict_proba(X[test_idx])[:, 1]
            results.append({
                "scenario": scenario, "model": name, **scores(y[test_idx], prob),
                "homograph_miss_rate": round(float((model.predict_proba(X_h)[:, 1] < 0.5).mean()), 4),
                "idn_false_alarm": round(float((model.predict_proba(X_i)[:, 1] >= 0.5).mean()), 4),
            })
            print(f"[{scenario}] {name}: F1 {results[-1]['f1']}, lolos homograph {results[-1]['homograph_miss_rate']}")

        xgb = models["XGBoost"]
        thr = fpr_threshold(y[val_idx], xgb.predict_proba(X[val_idx])[:, 1])
        thresholds[scenario] = round(thr, 4)
        artifact["scenarios"][scenario] = {
            "features": feats, "columns": matrix_columns(feats, tld_vocab), "model": xgb, "threshold": thr,
        }

    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    # Pickle XGBoost hanya bisa dibaca di OS tempat ia dibuat, jadi nama file mengikuti OS.
    if platform.system() == "Windows":
        model_path = ROOT / "models" / "phishguard_windows.joblib"
    else:
        model_path = ROOT / "models" / "phishguard_linux.joblib"
    joblib.dump(artifact, model_path)
    metrics = {
        "results": results,
        "rule_baseline_accuracy": eda["rule_accuracy"],
        "thresholds": thresholds,
        "sizes": {"train": len(train_idx), "val": len(val_idx), "test": len(test_idx),
                  "homograph": len(homograph_rows), "idn": len(idn_rows)},
        "homograph_examples": homograph_hosts[:12],
    }
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    (ROOT / "reports" / "eda.json").write_text(json.dumps(eda, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Selesai dalam {time.time() - t0:.0f} detik. Model: models/{model_path.name}")


if __name__ == "__main__":
    main()
