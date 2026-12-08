import json
import platform
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

from phishguard.features import extract_features, to_matrix

ROOT = Path(__file__).parent
# Pickle XGBoost tidak portabel antar OS (format rng_state beda), jadi tiap OS punya file model sendiri.
if platform.system() == "Windows":
    MODEL_PATH = ROOT / "models" / "phishguard_windows.joblib"
else:
    MODEL_PATH = ROOT / "models" / "phishguard_linux.joblib"
METRICS_PATH = ROOT / "reports" / "metrics.json"
EDA_PATH = ROOT / "reports" / "eda.json"

LABELS = {
    "host_len": "Panjang domain",
    "n_labels": "Jumlah bagian domain",
    "n_subdomains": "Jumlah subdomain",
    "n_hyphens": "Jumlah tanda hubung",
    "n_digits": "Jumlah angka",
    "digit_ratio": "Rasio angka",
    "letter_ratio": "Rasio huruf",
    "entropy": "Keacakan nama domain",
    "is_ip": "Domain berupa alamat IP",
    "tld_len": "Panjang akhiran domain",
    "longest_label": "Bagian domain terpanjang",
    "suspicious_words": "Kata khas phishing (login, verify, ...)",
    "free_hosting": "Di layanan hosting gratis",
    "brand_in_subdomain": "Nama brand di subdomain",
    "is_punycode": "Domain punycode (xn--)",
    "n_non_ascii": "Jumlah huruf non-ASCII",
    "mixed_script": "Campuran alfabet dalam satu nama",
    "skeleton_brand_match": "Mirip persis dengan brand tapi bukan brand",
    "brand_edit_distance": "Jarak ejaan ke brand terdekat",
}

EXAMPLES = {
    "paypal.com": "https://www.paypal.com",
    "pаypal.com (а Cyrillic)": "https://pаypal.com/signin",
    "paypa1.com": "https://paypa1.com",
    "bca.co.id di subdomain": "https://secure-bca.co.id.login-verify.xyz/akun",
    "web.app acak": "https://kilik-eb4d5.web.app/",
    "tokopedia.com/cart": "https://www.tokopedia.com/cart",
}

st.set_page_config(page_title="Cek URL Phishing", layout="wide")
# Rapatkan jarak atas halaman supaya bagian pemeriksaan muat satu layar
st.markdown("<style>.block-container{padding-top:2rem;padding-bottom:1rem}</style>", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


@st.cache_data
def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def predict(artifact: dict, scenario: str, feats: dict):
    spec = artifact["scenarios"][scenario]
    X = to_matrix([feats], spec["features"], artifact["tld_vocab"])
    model = spec["model"]
    prob = float(model.predict_proba(X)[0, 1])
    # Contributions are in log-odds; the last column is the bias term.
    contribs = model.get_booster().predict(xgb.DMatrix(X, feature_names=spec["columns"]), pred_contribs=True)[0][:-1]
    return prob, dict(zip(spec["columns"], contribs)), spec["threshold"]


def idn(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def verdict(prob: float, threshold: float) -> tuple[str, str]:
    if prob >= threshold:
        return "Phishing", "error"
    if prob >= 0.5:
        return "Mencurigakan", "warning"
    return "Kemungkinan aman", "success"


def reasons(contribs: dict, feats: dict, toward_phishing: bool) -> list[str]:
    sign = 1 if toward_phishing else -1
    ranked = sorted(contribs.items(), key=lambda kv: sign * kv[1], reverse=True)
    out = []
    for name, value in ranked:
        if sign * value <= 0 or len(out) == 3:
            break
        if name.startswith("tld_"):
            label = f"Akhiran domain .{feats['tld']}" if name != "tld_other" else f"Akhiran domain .{feats['tld']} jarang muncul"
            out.append(label)
        else:
            raw = feats[name]
            shown = f"{raw:.2f}" if isinstance(raw, float) else str(raw)
            out.append(f"{LABELS.get(name, name)}: {shown}")
    return out


artifact = load_model()
metrics = load_json(METRICS_PATH)
eda = load_json(EDA_PATH)

if artifact is None:
    st.error(f"Model `models/{MODEL_PATH.name}` untuk OS ini belum ada. Jalankan `uv run python scripts/train.py` "
             "di folder proyek, lalu muat ulang halaman ini.")
    st.stop()

if "url" not in st.session_state:
    st.session_state.url = ""


def use_example(example: str) -> None:
    # Callbacks run before the widgets are rebuilt, so the text input can still be updated here.
    st.session_state.url = example
    st.session_state.run = True


# Baris atas: kiri input, kanan hasil. Semua yang dipakai untuk memeriksa URL muat satu layar.
st.title("Cek URL Phishing")
col_input, col_result = st.columns(2, gap="large")
col_input.caption("Model XGBoost yang menilai URL hanya dari teks domainnya. Dilatih pada dataset PhiUSIIL (UCI, 235.795 URL).")

with col_input:
    with st.form("check"):
        url = st.text_input("URL", key="url", placeholder="Tempel URL, misalnya https://www.tokopedia.com/cart")
        submitted = st.form_submit_button("Periksa URL", type="primary")

    st.write("Coba contoh:")
    cols = st.columns(3)
    for i, (label, example) in enumerate(EXAMPLES.items()):
        cols[i % 3].button(label, key=f"ex{i}", width="stretch", on_click=use_example, args=(example,))


with col_result:
    run = submitted or st.session_state.pop("run", False)
    if not run:
        st.info("Hasil pemeriksaan muncul di sini. Tempel URL di kiri atau pilih salah satu contoh.")
    else:
        url = st.session_state.url.strip()
        if not url:
            st.warning("Masukkan URL dulu, lalu tekan Periksa URL.")
        else:
            feats = extract_features(url)
            prob_c, contribs_c, thr_c = predict(artifact, "C", feats)
            prob_b, _, thr_b = predict(artifact, "B", feats)
            label, kind = verdict(prob_c, thr_c)

            getattr(st, kind)(f"**{label}**. Peluang phishing {prob_c:.0%} (batas phishing {thr_c:.0%}).")

            # Dibuat setelah kotak vonis supaya vonis tetap di atas, selebar kolom hasil
            col_result_1, col_result_2 = st.columns(2, gap="small")

            with col_result_1:
                ascii_host = feats["host"].encode("idna").decode("ascii", "ignore") if feats["n_non_ascii"] else feats["host"]
                st.markdown(f"Domain yang dinilai: `{feats['host']}`  \nDomain terdaftar: `{feats['registered_domain']}`")
                if ascii_host != feats["host"]:
                    st.markdown(f"Bentuk asli yang dikirim browser: `{ascii_host}`")

                st.markdown("**Alasan utama**")
                for line in reasons(contribs_c, feats, toward_phishing=prob_c >= 0.5) or ["Tidak ada fitur yang menonjol."]:
                    st.markdown(f"- {line}")

            with col_result_2:
                st.markdown("**Dengan dan tanpa fitur homograph**")
                st.metric("Tanpa fitur homograph (skenario B)", f"{prob_b:.0%}", verdict(prob_b, thr_b)[0], delta_color="off")
                st.metric("Dengan fitur homograph (skenario C)", f"{prob_c:.0%}", label, delta_color="off")
                if feats["mixed_script"] or feats["skeleton_brand_match"]:
                    st.caption("Domain ini memakai huruf yang mirip dengan huruf Latin. Di layar terlihat seperti nama asli, tapi bagi komputer berbeda.")

st.divider()

# Baris bawah: kiri kinerja model, kanan jalan pintas di dataset.
col_metrics, col_eda = st.columns(2, gap="large")

with col_metrics:
    st.subheader("Kinerja model")
    if metrics is None:
        st.info("Laporan metrik belum ada. Jalankan ulang `scripts/train.py`.")
    else:
        table = pd.DataFrame(metrics["results"]).rename(columns={
            "scenario": "Skenario", "model": "Model", "precision": "Precision", "recall": "Recall",
            "f1": "F1", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "accuracy": "Akurasi",
            "homograph_miss_rate": "Homograph lolos", "idn_false_alarm": "Alarm palsu IDN",
        })
        st.dataframe(table, hide_index=True, width="stretch")
        sizes = metrics["sizes"]
        st.caption(
            f"Data uji: {idn(sizes['test'])} URL. Set homograph: {idn(sizes['homograph'])} domain palsu buatan sendiri. "
            f"Set IDN sah: {sizes['idn']} domain. Skenario A memakai 54 fitur asli termasuk jalan pintas; "
            "B memakai fitur domain; C menambah fitur homograph."
        )

with col_eda:
    if eda is not None:
        st.subheader("Jalan pintas di dataset")
        st.write(
            f"Aturan if-else tiga syarat (HTTPS, diawali www, URLSimilarityIndex = 100) sudah benar "
            f"{str(eda['rule_accuracy']).replace('.', ',')}% tanpa machine learning. Penyebabnya terlihat dari format URL di bawah."
        )
        fmt = pd.DataFrame(eda["format"]).melt(id_vars="ciri", var_name="Kelas", value_name="Persen")
        chart = (
            alt.Chart(fmt, title="Persentase URL dengan ciri tertentu, per kelas")
            .mark_bar()
            .encode(
                # Label dipecah per kata supaya kelima label muat tanpa disembunyikan karena bertumpuk
                x=alt.X("ciri:N", title=None, sort=None,
                        axis=alt.Axis(labelAngle=0, labelOverlap=False, labelExpr="split(datum.label, ' ')")),
                y=alt.Y("Persen:Q", scale=alt.Scale(domain=[0, 100])),
                xOffset="Kelas:N",
                color=alt.Color("Kelas:N", scale=alt.Scale(domain=["sah", "phishing"], range=["#1d5a7a", "#c0562b"])),
                tooltip=["ciri", "Kelas", "Persen"],
            )
            .properties(height=300)
        )
        st.altair_chart(chart, width="stretch")
        st.caption(
            f"{idn(eda['rows'])} URL ({idn(eda['legit'])} sah, {idn(eda['phishing'])} phishing), "
            f"{eda['duplicates']} duplikat, {eda['punycode_urls']} URL punycode (semuanya phishing)."
        )
