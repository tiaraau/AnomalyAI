"""
AnomalyAI - Dashboard Streamlit
================================
Deteksi anomali multivariat dengan Shallow Autoencoder; hyperparameter dioptimasi dengan
Simulated Annealing (SA) dan Genetic Algorithm (GA).

Jalankan lokal :  streamlit run app.py
Deploy         :  lihat README.md (Streamlit Community Cloud)
"""
import hashlib
import io
import json
import os

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="AnomalyAI", page_icon="🛰️", layout="wide",
                   initial_sidebar_state="expanded")
alt.data_transformers.disable_max_rows()

# =============================================================================
# Gaya tampilan (dipasang sebelum PyTorch dimuat agar ikon loading langsung berubah)
# =============================================================================
st.markdown("""
<style>
.block-container {padding-top: 3.2rem; padding-bottom: 3rem; max-width: 1450px;}
.hero {background: linear-gradient(120deg, #1E3A8A 0%, #2563EB 50%, #7C3AED 100%);
       border-radius: 20px; padding: 26px 32px 22px 32px; margin-bottom: 1.2rem;
       box-shadow: 0 10px 30px rgba(37, 99, 235, 0.25);}
.hero h1 {color: #F8FAFC !important; font-size: 2.05rem; margin: 0 0 4px 0; padding: 0;
          font-weight: 800; letter-spacing: -0.01em;}
.hero p {color: #DBEAFE; margin: 0; font-size: 1rem;}
.chips {margin-top: 14px; display: flex; flex-wrap: wrap; gap: 8px;}
.chip {background: rgba(255,255,255,0.15); border: 1px solid rgba(255,255,255,0.30);
       color: #F8FAFC; padding: 4px 12px; border-radius: 999px; font-size: 0.82rem;}
.kpi {border: 1px solid rgba(148,163,184,0.30); border-radius: 16px; padding: 16px 18px;
      background: rgba(148,163,184,0.07); height: 100%;}
.kpi .label {font-size: 0.74rem; opacity: 0.70; text-transform: uppercase;
             letter-spacing: .06em; font-weight: 600;}
.kpi .value {font-size: 1.75rem; font-weight: 800; margin-top: 4px; line-height: 1.15;}
.kpi .sub {font-size: 0.84rem; opacity: 0.80; margin-top: 4px;}
.kpi .up {color: #606C38; font-weight: 700;}
.kpi .down {color: #BC4749; font-weight: 700;}
.step {border: 1px solid rgba(148,163,184,0.30); border-radius: 16px; padding: 18px;
       background: rgba(148,163,184,0.06); height: 100%;}
.step .num {display: inline-block; width: 30px; height: 30px; border-radius: 50%;
            background: linear-gradient(135deg, #2563EB, #7C3AED); color: white;
            text-align: center; line-height: 30px; font-weight: 800; margin-bottom: 10px;}
.step h4 {margin: 0 0 6px 0; font-size: 1.02rem;}
.step p {margin: 0; font-size: 0.88rem; opacity: 0.85;}
.badge {display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 0.78rem;
        font-weight: 700; color: white; margin-right: 4px;}
.section-title {font-size: 1.15rem; font-weight: 700; margin: 0.6rem 0 0.2rem 0;}
div[data-testid="stMetric"] {border: 1px solid rgba(148,163,184,0.30); border-radius: 14px;
       padding: 12px 16px; background: rgba(148,163,184,0.06);}
.stTabs [data-baseweb="tab-list"] {gap: 6px;}
.stTabs [data-baseweb="tab"] {padding: 8px 16px; border-radius: 10px 10px 0 0;
       font-weight: 600;}
section[data-testid="stSidebar"] .stButton button {font-weight: 700; padding: 0.6rem;}

/* ---- ikon loading kustom (menggantikan ikon perenang bawaan Streamlit) ---- */
[data-testid="stStatusWidgetRunningManIcon"] {display: none !important;}
[data-testid="stStatusWidgetRunningIcon"] {display: flex !important; align-items: center; gap: 8px;
       width: auto !important; height: auto !important; margin-right: 14px; overflow: visible !important;}
[data-testid="stStatusWidgetRunningIcon"]::before {
    content: ""; display: block; flex: 0 0 22px; width: 22px; height: 22px; border-radius: 50%;
    background: conic-gradient(from 0deg, #6B9080, #D4A373, #7F5539, rgba(107,144,128,0));
    -webkit-mask: radial-gradient(farthest-side, transparent calc(100% - 4px), #000 calc(100% - 3px));
            mask: radial-gradient(farthest-side, transparent calc(100% - 4px), #000 calc(100% - 3px));
    animation: aai-spin 0.9s linear infinite;}
[data-testid="stStatusWidgetRunningIcon"]::after {
    content: "Memproses…"; font-size: 0.85rem; font-weight: 600; opacity: 0.75;
    white-space: nowrap;}
@keyframes aai-spin {to {transform: rotate(360deg);}}
/* ---- layar pemuatan awal ---- */
.aai-loader {display: flex; flex-direction: column; align-items: center; justify-content: center;
       min-height: 60vh; gap: 18px; text-align: center;}
.aai-ring {width: 64px; height: 64px; border-radius: 50%;
       background: conic-gradient(from 0deg, #6B9080, #D4A373, #7F5539, rgba(107,144,128,0));
       -webkit-mask: radial-gradient(farthest-side, transparent calc(100% - 8px), #000 calc(100% - 7px));
               mask: radial-gradient(farthest-side, transparent calc(100% - 8px), #000 calc(100% - 7px));
       animation: aai-spin 0.9s linear infinite;}
.aai-loader h3 {margin: 0; font-weight: 800;}
.aai-loader p {margin: 0; opacity: 0.7;}

/* ===== Palet krem-sage ===== */
.stApp, .stApp p, .stApp span, .stApp label, .stApp li, .stApp div, .stApp h1, .stApp h2,
.stApp h3, .stApp h4, .stApp td, .stApp th {font-weight: 700 !important;}
.hero {background: #CCD5AE !important; box-shadow: 0 8px 24px rgba(212,163,115,0.25) !important;}
.hero h1, .hero p {color: #7F5539 !important;}
.chip {background: rgba(254,250,224,0.65) !important; border: 1px solid #D4A373 !important;
        color: #7F5539 !important;}
.kpi, .step, div[data-testid="stMetric"] {background: #FAEDCD !important;
        border-color: #E9D5B5 !important;}
.step .num {background: #D4A373 !important;}
div[data-testid="stAlertContainer"], div[data-testid="stAlert"] > div {background: #FAEDCD !important;
       color: #7F5539 !important; border: 1px solid #E9D5B5 !important; border-radius: 14px !important;}
div[data-testid="stAlert"] p {color: #7F5539 !important;}
.hero .eyebrow {display: inline-block; font-size: 0.78rem; letter-spacing: .08em; text-transform: uppercase;
       background: rgba(254,250,224,0.7); color: #7F5539; padding: 3px 12px; border-radius: 999px;
       margin-bottom: 10px;}
.hero .who {margin-top: 12px; font-size: 0.9rem; color: #7F5539; opacity: .9;}
.footer {margin-top: 2.5rem; padding-top: 1rem; border-top: 1px solid #E9D5B5; font-size: .82rem;
       opacity: .8; text-align: center;}
</style>
""", unsafe_allow_html=True)

_loader = st.empty()
_loader.markdown('<div class="aai-loader"><div class="aai-ring"></div>'
                 '<h3>AnomalyAI</h3><p>Menyiapkan autoencoder dan PyTorch…</p></div>',
                 unsafe_allow_html=True)
import anomalyai_core as core  # noqa: E402  (impor berat: PyTorch)
_loader.empty()

AI4I_LOCAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "ai4i2020.csv")
METHODS = list(core.METHODS)
COLORS = {"AE standar": "#A5A58D", "AE-SA": "#6B9080", "AE-GA": "#BC6C25"}
CLASS_COLORS = {"Normal": "#A5A58D", "Anomali": "#BC4749"}
OUTCOME = {"TN": ("#D6D3C0", "circle"), "TP": ("#6B9080", "circle"),
           "FP": ("#DDA15E", "triangle-up"), "FN": ("#BC4749", "cross")}
HIGHER_BETTER = ["Precision", "Recall", "F1", "ROC_AUC", "AP"]
LOWER_BETTER = ["FPR", "Objektif_val", "Waktu_total_s"]


# =============================================================================
# Utilitas
# =============================================================================
@st.cache_data(show_spinner=False)
def get_simulated(sid, rep):
    data, _, _, _ = core.generate_data(sid, rep)
    return data


@st.cache_data(show_spinner=False)
def get_ai4i_from_bytes(file_bytes, include_type):
    return core.load_ai4i(io.BytesIO(file_bytes), include_type)


@st.cache_data(show_spinner="Mengunduh AI4I 2020 dari UCI...", ttl=24 * 3600)
def get_ai4i_from_uci(include_type):
    path = AI4I_LOCAL
    if not os.path.exists(path):
        try:
            core.download_ai4i(path)
        except OSError:
            path = core.download_ai4i("/tmp/ai4i2020.csv")
    return core.load_ai4i(path, include_type)


@st.cache_data(show_spinner=False)
def get_uploaded(file_bytes, label_col):
    return core.load_csv(io.BytesIO(file_bytes), label_col)

# ---- CSV berlabel: membaca file mentah dan menebak kolom label / kolom ID ----
LABEL_GUESS = {"label", "class", "kelas", "target", "anomali", "anomaly", "outlier", "y",
               "machine failure"}
ID_HINTS = {"id", "no", "nomor", "no.", "index", "idx", "udi", "kode"}


@st.cache_data(show_spinner=False)
def read_raw_csv(file_bytes):
    df = pd.read_csv(io.BytesIO(file_bytes), sep=None, engine="python")
    df.columns = [str(c).strip().lstrip("\ufeff") for c in df.columns]
    return df


def looks_like_id(name, s):
    """True jika kolom kemungkinan besar hanya nomor/ID baris (tidak dipakai sebagai variabel)."""
    n = name.strip().lower()
    if n in ID_HINTS or n.startswith("unnamed") or n.endswith("_id") or n.startswith("id_") \
            or n.endswith(" id"):
        return True
    return bool(pd.api.types.is_integer_dtype(s) and len(s) > 1 and s.is_unique
                and (s.diff().dropna() == 1).all())

def data_hash(df):
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=True).values.tobytes()).hexdigest()


def est_seconds_per_eval(n_train, epochs, batch_size):
    """Perkiraan kasar waktu satu evaluasi (dikalibrasi pada CPU biasa)."""
    return 0.03 + 2.2e-5 * n_train * epochs * (32 / batch_size) ** 0.8


def fmt_dur(sec):
    return f"{sec:.0f} detik" if sec < 90 else f"{sec / 60:.1f} menit"


def kpi(label, value, sub="", color=None):
    style = f' style="color:{color}"' if color else ""
    return (f'<div class="kpi"><div class="label">{label}</div>'
            f'<div class="value"{style}>{value}</div><div class="sub">{sub}</div></div>')


def badge(name):
    return f'<span class="badge" style="background:{COLORS[name]}">{name}</span>'


def fld(name):
    """Nama kolom aman untuk Altair (titik dan kurung siku di-escape)."""
    for ch in ".[]":
        name = name.replace(ch, "\\" + ch)
    return name


def to_csv_bytes(df, index=False):
    return df.to_csv(index=index).encode("utf-8")


def method_color():
    return alt.Scale(domain=METHODS, range=[COLORS[m] for m in METHODS])


def styled_summary(df):
    fmt = {c: "{:.4f}" for c in df.columns if df[c].dtype.kind == "f"}
    fmt["eta"] = "{:.2e}"
    best = "background-color: #CCD5AE; font-weight: 700"
    sty = df.style.format(fmt)
    sty = sty.highlight_max(subset=[c for c in HIGHER_BETTER if c in df], props=best)
    sty = sty.highlight_min(subset=[c for c in LOWER_BETTER if c in df], props=best)
    return sty


def show(chart):
    st.altair_chart(chart, width="stretch", theme="streamlit")


# ----------------------------------------------------------------------------- grafik
def chart_scatter_data(df, fx, fy, label_col):
    d = df.copy()
    d["Kelas"] = np.where(d[label_col] == 1, "Anomali", "Normal")
    return alt.Chart(d).mark_circle(opacity=0.55).encode(
        x=alt.X(f"{fld(fx)}:Q", scale=alt.Scale(zero=False), title=fx),
        y=alt.Y(f"{fld(fy)}:Q", scale=alt.Scale(zero=False), title=fy),
        color=alt.Color("Kelas:N", scale=alt.Scale(domain=list(CLASS_COLORS),
                                                  range=list(CLASS_COLORS.values()))),
        size=alt.condition(alt.datum.Kelas == "Anomali", alt.value(45), alt.value(14)),
        order=alt.Order("Kelas:N", sort="ascending"),
        tooltip=[alt.Tooltip(fld(c), title=c) for c in df.columns],
    ).properties(height=400).interactive()


def chart_convergence(results):
    hist = pd.concat([results[m]["search"]["history"].assign(Metode=m)
                      for m in ("AE-SA", "AE-GA")])
    color = alt.Color("Metode:N", scale=method_color(), legend=alt.Legend(orient="top"))
    x = alt.X("evaluasi:Q", title="Evaluasi fungsi objektif")
    line = alt.Chart(hist).mark_line(strokeWidth=3, interpolate="step-after").encode(
        x=x, y=alt.Y("terbaik:Q", title="1 − F1 validasi"), color=color)
    pts = alt.Chart(hist).mark_circle(size=60, opacity=0.45).encode(
        x=x, y="objektif:Q", color=color,
        tooltip=["Metode", "evaluasi", "H", "Z", alt.Tooltip("eta:Q", format=".2e"),
                 alt.Tooltip("objektif:Q", format=".4f", title="1 − F1 val")])
    base_val = 1 - results["AE standar"]["F1_val"]
    rule = alt.Chart(pd.DataFrame({"y": [base_val], "t": ["AE standar"]})).mark_rule(
        strokeDash=[6, 4], strokeWidth=2, color=COLORS["AE standar"]).encode(
        y="y:Q", tooltip=[alt.Tooltip("y:Q", format=".4f", title="AE standar")])
    return (rule + line + pts).properties(height=380).interactive()


def chart_metrics(summary, metrics=("Precision", "Recall", "F1", "ROC_AUC", "AP")):
    long = summary.reset_index().melt(id_vars="Metode", value_vars=list(metrics),
                                      var_name="Metrik", value_name="Nilai")
    base = alt.Chart(long).encode(
        x=alt.X("Metrik:N", sort=list(metrics), title=None, axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset("Metode:N", sort=METHODS),
        y=alt.Y("Nilai:Q", scale=alt.Scale(domain=[0, 1.08]), title="Nilai (data testing)"))
    bars = base.mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5).encode(
        color=alt.Color("Metode:N", scale=method_color(), legend=alt.Legend(orient="top")),
        tooltip=["Metode", "Metrik", alt.Tooltip("Nilai:Q", format=".4f")])
    text = base.mark_text(dy=-7, fontSize=10, color="#7F5539").encode(text=alt.Text("Nilai:Q", format=".2f"))
    return (bars + text).properties(height=360)


def chart_time(summary):
    d = summary.reset_index()[["Metode", "Waktu_optimasi_s", "Waktu_training_akhir_s"]].melt(
        id_vars="Metode", var_name="Komponen", value_name="Detik")
    d["Komponen"] = d["Komponen"].map({"Waktu_optimasi_s": "Optimasi",
                                       "Waktu_training_akhir_s": "Training akhir"})
    return alt.Chart(d).mark_bar(cornerRadiusEnd=4).encode(
        y=alt.Y("Metode:N", sort=METHODS, title=None, axis=alt.Axis(labelOverlap=False)),
        x=alt.X("Detik:Q", stack=True, title="Detik"),
        color=alt.Color("Komponen:N", scale=alt.Scale(domain=["Optimasi", "Training akhir"],
                                                      range=["#6B9080", "#CCD5AE"]),
                        legend=alt.Legend(orient="top")),
        tooltip=["Metode", "Komponen", alt.Tooltip("Detik:Q", format=".2f")],
    ).properties(height=240)


def chart_confusion(y_true, pred, title):
    rows = []
    for ai, a in [(0, "Normal"), (1, "Anomali")]:
        for pi, p in [(0, "Normal"), (1, "Anomali")]:
            rows.append({"Aktual": a, "Prediksi": p,
                         "n": int(((y_true == ai) & (pred == pi)).sum())})
    d = pd.DataFrame(rows)
    thr = d.n.max() / 2
    base = alt.Chart(d).encode(
        x=alt.X("Prediksi:N", sort=["Normal", "Anomali"], axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Aktual:N", sort=["Normal", "Anomali"]))
    rect = base.mark_rect(cornerRadius=8).encode(
        color=alt.Color("n:Q", scale=alt.Scale(range=["#FEFAE0", "#7F5539"]), legend=None),
        tooltip=["Aktual", "Prediksi", "n"])
    text = base.mark_text(fontSize=22, fontWeight="bold").encode(
        text="n:Q", color=alt.condition(alt.datum.n > thr, alt.value("white"),
                                        alt.value("#0F172A")))
    return (rect + text).properties(title=title, height=230)


def chart_error_hist(errors, y_true, tau):
    d = pd.DataFrame({"error": errors, "Kelas": np.where(y_true == 1, "Anomali", "Normal")})
    hist = alt.Chart(d).mark_bar(opacity=0.65, binSpacing=0).encode(
        x=alt.X("error:Q", bin=alt.Bin(maxbins=45), title="Reconstruction error"),
        y=alt.Y("count():Q", stack=None, title="Frekuensi"),
        color=alt.Color("Kelas:N", scale=alt.Scale(domain=list(CLASS_COLORS),
                                                  range=list(CLASS_COLORS.values())),
                        legend=alt.Legend(orient="top")),
        tooltip=["Kelas", alt.Tooltip("count():Q", title="Jumlah")])
    rule = alt.Chart(pd.DataFrame({"tau": [tau]})).mark_rule(
        color="#7F5539", strokeWidth=3, strokeDash=[7, 4]).encode(
        x="tau:Q", tooltip=[alt.Tooltip("tau:Q", format=".4f", title="Threshold τ")])
    return (hist + rule).properties(height=380)


def chart_outcome(test_df, gx, gy, kind):
    d = test_df[[gx, gy]].copy()
    d["Hasil"] = kind
    order = ["TN", "TP", "FP", "FN"]
    return alt.Chart(d).mark_point(filled=True, opacity=0.85).encode(
        x=alt.X(f"{fld(gx)}:Q", scale=alt.Scale(zero=False), title=gx),
        y=alt.Y(f"{fld(gy)}:Q", scale=alt.Scale(zero=False), title=gy),
        color=alt.Color("Hasil:N", scale=alt.Scale(domain=order,
                                                  range=[OUTCOME[k][0] for k in order]),
                        legend=alt.Legend(orient="top")),
        shape=alt.Shape("Hasil:N", scale=alt.Scale(domain=order,
                                                  range=[OUTCOME[k][1] for k in order])),
        size=alt.condition(alt.datum.Hasil == "TN", alt.value(25), alt.value(90)),
        tooltip=[alt.Tooltip(fld(gx), title=gx), alt.Tooltip(fld(gy), title=gy), "Hasil"],
    ).properties(height=380).interactive()


# =============================================================================
# Sidebar
# =============================================================================
with st.sidebar:
    st.markdown("## 📈 AnomalyAI")
    st.caption("Autoencoder · Simulated Annealing · Genetic Algorithm")

    st.markdown("### 1. Data")
    source = st.radio("Sumber data", ["Simulasi", "AI4I 2020", "CSV berlabel"],
                      help="CSV berlabel: setelah file diunggah, pilih kolom label dan kolom variabel.")
    label_col, data, data_info = "Label", None, None

    if source == "Simulasi":
        sid = st.selectbox("Skenario", list(core.SCENARIOS), index=4,
                           format_func=core.scenario_label)
        rep = st.number_input("Replikasi (seed data)", 1, 1000, 1)
        data = get_simulated(sid, int(rep))
        data_name = f"Simulasi S{sid}"
    elif source == "AI4I 2020":
        include_type = st.checkbox("Sertakan Type (L/M/H) sebagai dummy", False)
        cara = st.radio("Ambil data dari", ["File bawaan / unduh dari UCI", "Unggah ai4i2020.csv"])
        try:
            if cara.startswith("File"):
                data, data_info = get_ai4i_from_uci(include_type)
            else:
                up = st.file_uploader("File ai4i2020.csv", type="csv")
                if up is not None:
                    data, data_info = get_ai4i_from_bytes(up.getvalue(), include_type)
        except Exception as err:
            st.error(f"Gagal memuat AI4I: {err}. Coba unggah file ai4i2020.csv secara manual.")
        data_name = "AI4I 2020"
    else:
        up = st.file_uploader("File CSV", type=["csv", "txt"])
        raw_csv = None
        if up is not None:
            try:
                raw_csv = read_raw_csv(up.getvalue())
            except Exception as err:
                st.error(f"Gagal membaca CSV: {err}")
        if raw_csv is not None:
            cols = list(raw_csv.columns)
            guess = next((c for c in cols if c.strip().lower() in LABEL_GUESS), cols[-1])
            label_col = st.selectbox("Kolom label (0 = normal, 1 = anomali)", cols,
                                     index=cols.index(guess))
            numeric = [c for c in cols if c != label_col
                       and pd.api.types.is_numeric_dtype(raw_csv[c])]
            text_cols = [c for c in cols if c != label_col and c not in numeric]
            id_cols = [c for c in numeric if looks_like_id(c, raw_csv[c])]
            feats = st.multiselect("Kolom variabel", numeric,
                                   default=[c for c in numeric if c not in id_cols],
                                   help="Kolom teks tidak ditawarkan. Kolom yang mirip ID/nomor "
                                        "baris tidak dicentang otomatis.")
            if id_cols:
                st.caption(f"Tidak dicentang (mirip ID): {', '.join(id_cols)}")
            if text_cols:
                st.caption(f"Diabaikan (bukan angka): {', '.join(text_cols)}")
            lab = pd.to_numeric(raw_csv[label_col], errors="coerce")
            if not set(lab.dropna().unique()) <= {0, 1}:
                st.error(f"Kolom label '{label_col}' harus berisi 0 (normal) dan 1 (anomali).")
            elif len(feats) < 2:
                st.warning("Pilih minimal 2 kolom variabel.")
            else:
                data = raw_csv[feats].assign(**{label_col: lab})
                data = data.dropna().reset_index(drop=True)
                data[label_col] = data[label_col].astype(int)
                n_drop = len(raw_csv) - len(data)
                if n_drop:
                    st.caption(f"{n_drop} baris dengan nilai kosong dibuang.")
        data_name = "CSV berlabel"

    st.markdown("### 2. Autoencoder")
    epochs = st.slider("Epoch per training", 5, 100, 20, 5,
                       help="Sama untuk AE standar, SA, dan GA agar perbandingan adil.")
    batch_size = st.select_slider("Batch size", [16, 32, 64, 128], 32)

    st.markdown("### 3. Optimasi")
    budget = st.slider("Budget evaluasi (SA = GA)", 10, 200, 20, 10,
                       help="Uji coba: 20. Hasil akhir: 50 atau lebih.")
    seed = int(st.number_input("Seed algoritma", 0, 10_000, core.SEED))
    warm = st.toggle("Warm start dari AE standar", True,
                     help="SA mulai dari (H=8, Z=2, η=0,001); GA memasukkannya ke populasi awal.")
    with st.expander("Parameter SA", icon=":material/thermostat:"):
        T0 = st.number_input("Suhu awal T₀", 0.001, 1.0, 0.05, 0.01, format="%.3f")
        alpha = st.slider("Laju pendinginan α", 0.70, 0.99, 0.90, 0.01)
    with st.expander("Parameter GA", icon=":material/genetics:"):
        pop_size = st.slider("Ukuran populasi", 4, 30, 10)
        pc = st.slider("Peluang crossover", 0.0, 1.0, 0.8, 0.05)
        pm = st.slider("Peluang mutasi", 0.0, 1.0, 0.2, 0.05)

    run_slot = st.empty()
    est_slot = st.empty()

SA_PARAMS = {"T0": T0, "alpha": alpha}
GA_PARAMS = {"pop_size": pop_size, "pc": pc, "pm": pm}

# =============================================================================
# Data dan preprocessing
# =============================================================================
D, prep_error = None, None
if data is not None:
    try:
        D = core.prepare_data(data, seed=core.SEED, label_col=label_col)
    except ValueError as err:
        prep_error = str(err)

with st.sidebar:
    run = run_slot.button("▶  Jalankan analisis", type="primary", width="stretch",
                          disabled=D is None)
    if D is not None:
        sec_eval = est_seconds_per_eval(len(D["X_train"]), epochs, batch_size)
        est_slot.caption(f"⏱️ Perkiraan waktu: ±{fmt_dur((2 * budget + 3) * sec_eval)}")

# ----------------------------------------------------------------------------- hero
if data is not None:
    y_all = data[label_col].to_numpy() if label_col in data else np.zeros(len(data))
    chips = [data_name, f"{len(data):,} observasi".replace(",", "."),
             f"{data.shape[1] - 1} variabel", f"{y_all.mean():.1%} anomali",
             f"{epochs} epoch", f"budget {budget}"]
else:
    chips = ["Pilih sumber data di panel kiri"]
st.markdown(
    '<div class="hero"><h1>AnomalyAI : Optimasi Shallow Autoencoder untuk Deteksi Anomali Multivariat</h1>'
    '<p>Pendekatan Simulated Annealing dan Genetic Algorithm dalam Optimasi Hyperparameter</p>'
    f'<div class="chips">{"".join(f"<span class=chip>{c}</span>" for c in chips)}</div></div>',
    unsafe_allow_html=True)

if data is None:
    st.info("👈 Pilih sumber data di panel kiri untuk memulai.")
    st.stop()
if prep_error:
    st.error(prep_error)
    st.stop()

config = {"data": data_hash(data), "epochs": epochs, "batch": batch_size, "budget": budget,
          "seed": seed, "warm": warm, "sa": SA_PARAMS, "ga": GA_PARAMS}
config_key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()

# =============================================================================
# Menjalankan analisis utama
# =============================================================================
if run:
    if budget < pop_size:
        st.error("Budget evaluasi harus lebih besar atau sama dengan ukuran populasi GA.")
        st.stop()
    with st.status("Menjalankan analisis...", expanded=True) as status:
        st.write("① Melatih AE standar dan mencari hyperparameter dengan **Simulated Annealing**")
        bar = st.progress(0.0)
        msg = st.empty()
        offset = {"SA": 0, "GA": budget}
        announced = {"GA": False}

        def callback(method, ev):
            if method == "GA" and not announced["GA"]:
                announced["GA"] = True
                st.write("② Mencari hyperparameter dengan **Genetic Algorithm**")
            bar.progress(min((offset[method] + ev.n_eval) / (2 * budget), 1.0))
            msg.caption(f"{method}: evaluasi {ev.n_eval}/{ev.budget} · "
                        f"objektif terbaik {ev.best_obj:.4f}")

        results = core.compare_methods(D, budget=budget, epochs=epochs, batch_size=batch_size,
                                       seed=seed, sa_params=SA_PARAMS, ga_params=GA_PARAMS,
                                       callback=callback, warm_start=warm)
        st.write("③ Melatih ulang model terbaik dan mengevaluasi data testing")
        status.update(label="Analisis selesai", state="complete", expanded=False)
    st.session_state.update(results=results, results_key=config_key, results_name=data_name)

results = st.session_state.get("results")
if results is not None and st.session_state.get("results_key") != config_key:
    st.warning("Data atau pengaturan berubah sejak analisis terakhir. "
               "Tekan **▶ Jalankan analisis** untuk memperbarui.")
    results = None

tabs = st.tabs([":material/dashboard: Ringkasan", ":material/table_chart: Data",
                ":material/tune: Optimasi", ":material/monitoring: Evaluasi",
                ":material/radar: Deteksi anomali", ":material/science: Analisis lanjutan",
                ":material/info: Tentang"])

# ----------------------------------------------------------------------------- Tentang
with tabs[6]:
    st.markdown('<div class="section-title">Alur project</div>', unsafe_allow_html=True)
    steps = [
        ("Persiapan data", "Data simulasi 9 skenario (proporsi anomali × pergeseran rata-rata) "
                           "dan data benchmark AI4I 2020 (UCI)."),
        ("Preprocessing", "Pemilihan fitur numerik, split stratified 60/20/20, standardisasi "
                          "di-fit pada data training normal."),
        ("Shallow Autoencoder", "p → H → Z → H → p, dilatih hanya dengan data normal. "
                                "Skor anomali = reconstruction error."),
        ("SA dan GA", "Mencari (H, Z, η) yang meminimalkan 1 − F1 validasi dengan budget "
                      "evaluasi yang sama."),
        ("Evaluasi", "Precision, Recall, F1, FPR, ROC-AUC, AP, confusion matrix, dan waktu "
                     "pada data testing."),
        ("Analisis lanjutan", "Sensitivitas α dan p_m, replikasi Monte Carlo, dan uji Wilcoxon."),
    ]
    for start in (0, 3):
        cols = st.columns(3)
        for col, (i, (t, d)) in zip(cols, enumerate(steps[start:start + 3], start=start + 1)):
            col.markdown(f'<div class="step"><div class="num">{i}</div><h4>{t}</h4>'
                         f'<p>{d}</p></div>', unsafe_allow_html=True)
        st.write("")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="section-title">Ruang pencarian</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame({
            "Hyperparameter": ["H (hidden neuron)", "Z (bottleneck)", "η (learning rate)"],
            "Ruang pencarian": ["4 – 16", "1 – min(4, p − 1, H − 1)", "10⁻⁴ – 10⁻¹ (log)"],
            "AE standar": ["8", "2", "0,001"]}), hide_index=True, width="stretch")
    with c2:
        st.markdown('<div class="section-title">Catatan metodologi</div>',
                    unsafe_allow_html=True)
        st.markdown("""
- Data testing **tidak pernah** dipakai saat pencarian.
- Threshold dipilih di data validasi (maksimum F1), lalu dibekukan.
- SA dan GA bersifat acak: kesimpulan diambil dari Monte Carlo, bukan satu run.
- AI4I 2020 adalah data sintetis (Matzka, 2020; UCI Machine Learning Repository).
""")

# ----------------------------------------------------------------------------- Data
with tabs[1]:
    y = data[label_col].to_numpy()
    c = st.columns(4)
    c[0].markdown(kpi("Observasi", f"{len(data):,}".replace(",", "."), data_name),
                  unsafe_allow_html=True)
    c[1].markdown(kpi("Variabel", D["p"], ", ".join(D["feature_names"][:3]) +
                      ("…" if D["p"] > 3 else "")), unsafe_allow_html=True)
    c[2].markdown(kpi("Anomali", int(y.sum()), f"{(y == 0).sum()} normal", "#BC4749"),
                  unsafe_allow_html=True)
    c[3].markdown(kpi("Proporsi anomali", f"{y.mean():.2%}", "dari seluruh data"),
                  unsafe_allow_html=True)
    if data_info:
        with st.expander("ℹ️ Ringkasan pembacaan AI4I"):
            st.json(data_info)
            st.caption("UDI, Product ID, dan mode kegagalan (TWF, HDF, PWF, OSF, RNF) dibuang; "
                       "mode kegagalan adalah bagian dari label (mencegah kebocoran).")
    st.write("")
    left, right = st.columns([1, 1.5])
    with left:
        st.markdown('<div class="section-title">Pembagian data</div>', unsafe_allow_html=True)
        split = core.split_summary(data, D, label_col)
        st.dataframe(split, hide_index=True, width="stretch")
        sp = split.iloc[[1, 2, 3]].melt(id_vars="Bagian", value_vars=["Normal", "Anomali"],
                                        var_name="Kelas", value_name="Jumlah")
        show(alt.Chart(sp).mark_bar(cornerRadiusEnd=4).encode(
            y=alt.Y("Bagian:N", title=None, sort=list(split.Bagian[1:]),
                    axis=alt.Axis(labelLimit=220, labelPadding=8)),
            x=alt.X("Jumlah:Q", stack=True),
            color=alt.Color("Kelas:N", scale=alt.Scale(domain=list(CLASS_COLORS),
                                                      range=list(CLASS_COLORS.values())),
                            legend=alt.Legend(orient="top")),
            tooltip=["Bagian", "Kelas", "Jumlah"]).properties(height=alt.Step(42)))
        st.markdown('<div class="section-title">Rata-rata per kelas</div>',
                    unsafe_allow_html=True)
        st.dataframe(data.groupby(label_col).mean(numeric_only=True).round(3)
                     .rename(index={0: "Normal", 1: "Anomali"}), width="stretch")
    with right:
        st.markdown('<div class="section-title">Sebaran data</div>', unsafe_allow_html=True)
        feats = D["feature_names"]
        a, b = st.columns(2)
        fx = a.selectbox("Sumbu X", feats, index=0)
        fy = b.selectbox("Sumbu Y", feats, index=min(1, len(feats) - 1))
        show(chart_scatter_data(data, fx, fy, label_col))
    with st.expander("🔎 Cek standardisasi data training (rata-rata ≈ 0, simpangan baku ≈ 1)"):
        st.dataframe(pd.DataFrame({"mean": D["X_train"].mean(0), "sd": D["X_train"].std(0)},
                                  index=D["feature_names"]).round(3), width="stretch")
    with st.expander("📄 Lihat 20 baris pertama"):
        st.dataframe(data.head(20), width="stretch")

# ----------------------------------------------------------------------------- belum jalan
if results is None:
    with tabs[0]:
        st.markdown('<div class="section-title">Mulai dalam tiga langkah</div>',
                    unsafe_allow_html=True)
        cols = st.columns(3)
        for col, (i, t, d) in zip(cols, [
                (1, "Pilih data", "Simulasi (S1–S9), AI4I 2020, atau CSV berlabel milik Anda."),
                (2, "Atur parameter", "Epoch, budget evaluasi, serta parameter SA dan GA "
                                      "di panel kiri."),
                (3, "Jalankan", "Tekan ▶ Jalankan analisis, lalu jelajahi hasilnya di setiap tab.")]):
            col.markdown(f'<div class="step"><div class="num">{i}</div><h4>{t}</h4>'
                         f'<p>{d}</p></div>', unsafe_allow_html=True)
        st.write("")
        st.info(f"⏱️ Dengan pengaturan sekarang, satu analisis diperkirakan "
                f"±{fmt_dur((2 * budget + 3) * sec_eval)}.")
    for t in tabs[2:6]:
        with t:
            st.info("Tekan **▶ Jalankan analisis** di panel kiri untuk melihat bagian ini.")
    st.stop()

summary = core.summary_table(results)
best_f1 = summary["F1"].idxmax()
base_f1 = results["AE standar"]["metrics"]["F1"]

# ----------------------------------------------------------------------------- Ringkasan
with tabs[0]:
    c = st.columns(4)
    best_gain = results[best_f1]["metrics"]["F1"] - base_f1
    cls = "up" if best_gain > 0 else ("down" if best_gain < 0 else "")
    c[0].markdown(kpi("Model terbaik (F1 testing)", best_f1,
                      f"F1 = {results[best_f1]['metrics']['F1']:.3f}", COLORS[best_f1]),
                  unsafe_allow_html=True)
    c[1].markdown(kpi("Peningkatan vs AE standar", f"{best_gain:+.3f}",
                      f'<span class="{cls}">F1 {base_f1:.3f} → '
                      f'{results[best_f1]["metrics"]["F1"]:.3f}</span>'),
                  unsafe_allow_html=True)
    c[2].markdown(kpi("Recall model terbaik", f"{results[best_f1]['metrics']['Recall']:.3f}",
                      f"Precision {results[best_f1]['metrics']['Precision']:.3f}"),
                  unsafe_allow_html=True)
    c[3].markdown(kpi("Waktu total SA + GA",
                      fmt_dur(results["AE-SA"]["time_s"] + results["AE-GA"]["time_s"]),
                      f"{results['AE-SA']['n_eval']} + {results['AE-GA']['n_eval']} evaluasi"),
                  unsafe_allow_html=True)
    st.write("")
    left, right = st.columns([1.25, 1])
    with left:
        st.markdown('<div class="section-title">Perbandingan metrik (data testing)</div>',
                    unsafe_allow_html=True)
        show(chart_metrics(summary))
    with right:
        st.markdown('<div class="section-title">Ringkasan per model</div>',
                    unsafe_allow_html=True)
        for m in METHODS:
            r = results[m]
            delta = "" if m == "AE standar" else \
                f" · <b>{r['metrics']['F1'] - base_f1:+.3f}</b> vs AE standar"
            st.markdown(f"{badge(m)} {core.theta_str(r['theta'])}<br>"
                        f"<small>F1 <b>{r['metrics']['F1']:.3f}</b> · Recall "
                        f"{r['metrics']['Recall']:.3f} · Precision {r['metrics']['Precision']:.3f}"
                        f"{delta} · {fmt_dur(r['time_s'])}</small>", unsafe_allow_html=True)
            st.write("")
        overfit = [m for m in ("AE-SA", "AE-GA")
                   if results[m]["F1_val"] > results["AE standar"]["F1_val"]
                   and results[m]["metrics"]["F1"] < base_f1]
        if overfit:
            st.warning(f"{' dan '.join(overfit)} lebih baik di validasi tetapi tidak di testing: "
                       "indikasi hyperparameter overfit pada data validasi.")
        st.info(icon=":material/lightbulb:", body="Satu run dipengaruhi keacakan SA/GA. Untuk kesimpulan laporan, gunakan "
                "Monte Carlo di tab 🧪 Analisis lanjutan.")
    mc = st.session_state.get("mc")
    if mc is not None and len(mc):
        st.markdown('<div class="section-title">Monte Carlo (rata-rata F1 testing ± sd)</div>',
                    unsafe_allow_html=True)
        m_f1 = mc.groupby("Metode")["F1"].agg(["mean", "std"]).reindex(METHODS)
        cols = st.columns(3)
        for col, (m, row) in zip(cols, m_f1.iterrows()):
            col.markdown(kpi(m, f"{row['mean']:.3f}", f"± {row['std']:.3f} · "
                             f"{mc[mc.Metode == m].shape[0]} run", COLORS[m]),
                         unsafe_allow_html=True)

# ----------------------------------------------------------------------------- Optimasi
with tabs[2]:
    c = st.columns(2)
    for col, m in zip(c, ("AE-SA", "AE-GA")):
        s = results[m]["search"]
        extra = (f"{s['info']['accept_rate']:.0%} langkah diterima" if m == "AE-SA"
                 else f"{s['info']['generasi']} generasi")
        col.markdown(kpi(f"{m} · hyperparameter terbaik", core.theta_str(s["best_theta"]),
                         f"F1 validasi {1 - s['best_obj']:.3f} · {s['n_eval']} evaluasi "
                         f"({s['cache_hits']} dari cache) · {extra} · {fmt_dur(s['time_s'])}",
                         COLORS[m]), unsafe_allow_html=True)
    st.write("")
    st.markdown('<div class="section-title">Kurva konvergensi</div>', unsafe_allow_html=True)
    st.caption("Garis = objektif terbaik sejauh ini, titik = kandidat yang dievaluasi, "
               "garis putus-putus = AE standar. Arahkan kursor untuk detail; scroll untuk zoom.")
    show(chart_convergence(results))
    st.markdown('<div class="section-title">Kandidat yang dievaluasi</div>',
                unsafe_allow_html=True)
    hist = pd.concat([results[m]["search"]["history"].assign(Metode=m)
                      for m in ("AE-SA", "AE-GA")])
    kandidat = alt.Chart(hist).mark_circle(opacity=0.65).encode(
        x=alt.X("H:Q", title="H (hidden neuron)",
                scale=alt.Scale(domain=[3.5, 16.5], nice=False),
                axis=alt.Axis(values=list(range(4, 17)), format="d")),
        y=alt.Y("eta:Q", title="η (learning rate)",
                scale=alt.Scale(type="log", domain=[0.00007, 0.15], nice=False),
                axis=alt.Axis(values=[0.0001, 0.001, 0.01, 0.1], format="~g")),
        color=alt.Color("Metode:N", scale=method_color(), legend=alt.Legend(orient="top")),
        size=alt.Size("objektif:Q", scale=alt.Scale(range=[350, 50]),
                      title="1 − F1 val (kecil = baik)",
                      legend=alt.Legend(orient="bottom", direction="horizontal", tickCount=4)),
        tooltip=["Metode", "evaluasi", "H", "Z", alt.Tooltip("eta:Q", format=".2e"),
                 alt.Tooltip("objektif:Q", format=".4f")])
    std = pd.DataFrame([{"Metode": "AE standar", "H": 8, "eta": 0.001,
                         "objektif": 1 - results["AE standar"]["F1_val"]}])
    titik_std = alt.Chart(std).mark_point(
        shape="diamond", filled=True, opacity=1, size=260, stroke="#7F5539", strokeWidth=2).encode(
        x="H:Q", y="eta:Q", color=alt.Color("Metode:N", scale=method_color()),
        tooltip=["Metode", "H", alt.Tooltip("eta:Q", format=".2e"),
                 alt.Tooltip("objektif:Q", format=".4f")]),
    zoom = alt.selection_interval(bind="scales", zoom="wheel![event.altKey]")
    show((kandidat.add_params(zoom) + titik_std).properties(height=600))

    st.markdown('<div class="section-title">Penurunan suhu SA</div>', unsafe_allow_html=True)
    temps = results["AE-SA"]["search"]["info"]["suhu"]
    td = pd.DataFrame({"Evaluasi": range(1, len(temps) + 1), "Suhu": temps})
    show(alt.Chart(td).mark_line(point=True, strokeWidth=2.5).encode(
        x="Evaluasi:Q", y=alt.Y("Suhu:Q", scale=alt.Scale(type="log"), title="Suhu T"),
        color=alt.value(COLORS["AE-SA"]),
        tooltip=["Evaluasi", alt.Tooltip("Suhu:Q", format=".2e")]).properties(height=200))
    with st.expander("📋 Riwayat evaluasi lengkap"):
        st.dataframe(hist, width="stretch", hide_index=True)
        st.download_button("⬇️ Unduh riwayat (CSV)", to_csv_bytes(hist),
                           "riwayat_optimasi.csv", "text/csv")

# ----------------------------------------------------------------------------- Evaluasi
with tabs[3]:
    c = st.columns(3)
    for col, m in zip(c, METHODS):
        f1 = results[m]["metrics"]["F1"]
        sub = "baseline" if m == "AE standar" else \
            f'<span class="{"up" if f1 >= base_f1 else "down"}">{f1 - base_f1:+.3f}</span> vs AE standar'
        col.markdown(kpi(f"F1 · {m}", f"{f1:.3f}", sub, COLORS[m]), unsafe_allow_html=True)
    st.write("")
    st.markdown('<div class="section-title">Tabel perbandingan</div>', unsafe_allow_html=True)
    st.dataframe(styled_summary(summary), width="stretch")
    st.caption("Hijau = nilai terbaik per kolom. Hyperparameter dan threshold dipilih pada data "
               "validasi; semua metrik dihitung pada data testing, kecuali Objektif_val.")
    st.download_button("⬇️ Unduh tabel perbandingan (CSV)", to_csv_bytes(summary, index=True),
                       "hasil_perbandingan.csv", "text/csv")
    c1, c2 = st.columns([1.4, 1])
    with c1:
        st.markdown('<div class="section-title">Metrik data testing</div>',
                    unsafe_allow_html=True)
        show(chart_metrics(summary))
    with c2:
        st.markdown('<div class="section-title">Waktu komputasi</div>', unsafe_allow_html=True)
        show(chart_time(summary))
        st.caption("Optimasi = seluruh evaluasi SA/GA; training akhir = melatih ulang model "
                   "terbaik.")
    st.markdown('<div class="section-title">Confusion matrix data testing</div>',
                unsafe_allow_html=True)
    c = st.columns(3)
    for col, m in zip(c, METHODS):
        r = results[m]
        with col:
            show(chart_confusion(D["y_test"], (r["test_errors"] > r["tau"]).astype(int),
                                 f"{m} · F1 {r['metrics']['F1']:.3f}"))

# ----------------------------------------------------------------------------- Deteksi
with tabs[4]:
    method = st.segmented_control("Model", METHODS, default=best_f1) \
        if hasattr(st, "segmented_control") else st.radio("Model", METHODS, horizontal=True,
                                                            index=METHODS.index(best_f1))
    method = method or best_f1
    r = results[method]
    pred = (r["test_errors"] > r["tau"]).astype(int)
    yt = D["y_test"]
    kind = np.where((pred == 1) & (yt == 1), "TP", np.where((pred == 1) & (yt == 0), "FP",
                    np.where((pred == 0) & (yt == 1), "FN", "TN")))
    c = st.columns(4)
    c[0].markdown(kpi("Terdeteksi benar (TP)", int((kind == "TP").sum()),
                      f"dari {int(yt.sum())} anomali", "#6B9080"), unsafe_allow_html=True)
    c[1].markdown(kpi("Alarm palsu (FP)", int((kind == "FP").sum()),
                      f"FPR {r['metrics']['FPR']:.3f}", "#DDA15E"), unsafe_allow_html=True)
    c[2].markdown(kpi("Terlewat (FN)", int((kind == "FN").sum()),
                      f"Recall {r['metrics']['Recall']:.3f}", "#BC4749"), unsafe_allow_html=True)
    c[3].markdown(kpi("Threshold τ", f"{r['tau']:.4f}", "dipilih di data validasi"),
                  unsafe_allow_html=True)
    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="section-title">Distribusi reconstruction error</div>',
                    unsafe_allow_html=True)
        show(chart_error_hist(r["test_errors"], yt, r["tau"]))
    with c2:
        st.markdown('<div class="section-title">Peta hasil deteksi</div>',
                    unsafe_allow_html=True)
        feats = D["feature_names"]
        a, b = st.columns(2)
        gx = a.selectbox("Sumbu X ", feats, index=0)
        gy = b.selectbox("Sumbu Y ", feats, index=min(1, len(feats) - 1))
        test_df = data.reset_index(drop=True).loc[D["test_ids"]]
        show(chart_outcome(test_df, gx, gy, kind))
    st.markdown('<div class="section-title">Kandidat anomali (reconstruction error terbesar)'
                '</div>', unsafe_allow_html=True)
    table = core.anomaly_table(data, D, r, label_col)
    n_show = st.slider("Jumlah baris", 10, 100, 20, 10)
    shown = table.head(n_show)
    st.dataframe(shown, width="stretch", hide_index=True, column_config={
        "Reconstruction_Error": st.column_config.ProgressColumn(
            "Reconstruction error", format="%.3f", min_value=0.0,
            max_value=float(table["Reconstruction_Error"].max())),
        "Prediksi": st.column_config.CheckboxColumn("Diprediksi anomali"),
        label_col: st.column_config.NumberColumn("Label asli", format="%d")})
    st.download_button("⬇️ Unduh hasil deteksi data testing (CSV)", to_csv_bytes(table),
                       f"hasil_deteksi_{method.replace(' ', '_')}.csv", "text/csv")

# ----------------------------------------------------------------------------- Analisis lanjutan
with tabs[5]:
    sec = results["AE standar"]["train_s"] + 0.02
    st.caption(f"⏱️ Waktu satu evaluasi pada data ini: ±{sec:.2f} detik.")
    st.markdown('<div class="section-title">Sensitivitas parameter algoritma</div>',
                unsafe_allow_html=True)
    st.caption("Satu parameter diubah, parameter lain tetap, diulang dengan beberapa seed "
               "pada data yang sedang dipakai.")
    c1, c2, c3 = st.columns(3)
    alphas = c1.multiselect("Nilai α (SA)", [0.70, 0.80, 0.85, 0.90, 0.95, 0.99],
                            [0.80, 0.90, 0.95])
    pms = c2.multiselect("Nilai p_m (GA)", [0.05, 0.10, 0.20, 0.30, 0.40, 0.60],
                         [0.05, 0.20, 0.40])
    n_seed = c3.slider("Jumlah seed", 1, 5, 3)
    est = (len(alphas) + len(pms)) * n_seed * (budget + 1) * sec
    if st.button(f"▶ Jalankan sensitivitas (±{fmt_dur(est)})", disabled=budget < pop_size):
        with st.status("Menjalankan analisis sensitivitas...", expanded=True) as status:
            bar = st.progress(0.0)
            seeds = tuple(range(1, n_seed + 1))
            parts, total, i = [], len(alphas) + len(pms), 0
            for v_list, m, param, base in [(alphas, "SA", "alpha", SA_PARAMS),
                                           (pms, "GA", "pm", GA_PARAMS)]:
                for v in sorted(v_list):
                    st.write(f"{m}: {param} = {v}")
                    parts.append(core.sensitivity_analysis(
                        D, m, param, [v], seeds=seeds, budget=budget, epochs=epochs,
                        batch_size=batch_size, base_params=base, warm_start=warm))
                    i += 1
                    bar.progress(i / total)
            status.update(label="✅ Sensitivitas selesai", state="complete", expanded=False)
        st.session_state.update(sens=pd.concat(parts, ignore_index=True), sens_key=config_key)
    sens = st.session_state.get("sens")
    if sens is not None and st.session_state.get("sens_key") == config_key:
        c = st.columns(2)
        for col, (m, lab) in zip(c, [("SA", "α (SA)"), ("GA", "p_m (GA)")]):
            d = sens[sens.Metode == m]
            if d.empty:
                continue
            color = COLORS[f"AE-{m}"]
            base = alt.Chart(d).encode(x=alt.X("Nilai:O", title=lab))
            with col:
                show((base.mark_errorbar(extent="stdev", color=color, thickness=2).encode(
                          y=alt.Y("Objektif_val:Q", title="1 − F1 validasi terbaik"))
                      + base.mark_circle(size=60, opacity=0.35, color=color).encode(
                          y="Objektif_val:Q", tooltip=["Nilai", "Seed", "Theta",
                                                       alt.Tooltip("Objektif_val:Q", format=".4f"),
                                                       alt.Tooltip("F1_test:Q", format=".4f")])
                      + base.mark_line(point=True, color=color, strokeWidth=3).encode(
                          y="mean(Objektif_val):Q")
                      ).properties(title=f"Sensitivitas {lab}", height=300))
        st.dataframe(sens.groupby(["Metode", "Parameter", "Nilai"])[
            ["Objektif_val", "F1_test", "Waktu_s"]].agg(["mean", "std"]).round(4),
            width="stretch")
        st.download_button("⬇️ Unduh hasil sensitivitas (CSV)", to_csv_bytes(sens),
                           "hasil_sensitivitas.csv", "text/csv")

    st.divider()
    st.markdown('<div class="section-title">Replikasi Monte Carlo (data simulasi)</div>',
                unsafe_allow_html=True)
    st.caption("Setiap skenario × replikasi: data dibangkitkan ulang, lalu ketiga metode "
               "dijalankan pada pembagian data yang sama dengan pengaturan di panel kiri.")
    c1, c2 = st.columns([2, 1])
    scen = c1.multiselect("Skenario", list(core.SCENARIOS), list(core.SCENARIOS),
                          format_func=lambda s: f"S{s}")
    n_rep = c2.slider("Replikasi per skenario", 1, 10, 3)
    est = len(scen) * n_rep * (2 * budget + 3) * est_seconds_per_eval(540, epochs, batch_size)
    if st.button(f"▶ Jalankan Monte Carlo (±{fmt_dur(est)})",
                 disabled=not scen or budget < pop_size):
        with st.status("Menjalankan Monte Carlo...", expanded=True) as status:
            bar = st.progress(0.0)
            msg = st.empty()

            def cb(k, n, text):
                bar.progress(k / n)
                msg.caption(f"{k}/{n} · {text}")

            mc = core.run_monte_carlo(
                scenarios=scen, reps=range(1, n_rep + 1), budget=budget, epochs=epochs,
                batch_size=batch_size, sa_params=SA_PARAMS, ga_params=GA_PARAMS,
                warm_start=warm, out_csv=None, verbose=False, callback=cb)
            status.update(label="✅ Monte Carlo selesai", state="complete", expanded=False)
        st.session_state["mc"] = mc
    mc = st.session_state.get("mc")
    if mc is not None and len(mc):
        agg = mc.groupby(["Skenario", "Metode"])["F1"].agg(["mean", "std"]).reset_index()
        agg["std"] = agg["std"].fillna(0)
        agg["lo"], agg["hi"] = agg["mean"] - agg["std"], agg["mean"] + agg["std"]
        agg["Label"] = agg["Skenario"].map(
            lambda s: f"S{s} (ε={core.SCENARIOS[s]['eps']:.0%}, δ={core.SCENARIOS[s]['delta']})")
        order = list(dict.fromkeys(agg.sort_values("Skenario")["Label"]))
        base = alt.Chart(agg).encode(
            x=alt.X("Label:N", sort=order, title=None, axis=alt.Axis(labelAngle=-30)),
            xOffset=alt.XOffset("Metode:N", sort=METHODS))
        show((base.mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
                  y=alt.Y("mean:Q", title="F1 testing (rata-rata ± sd)",
                          scale=alt.Scale(domain=[0, 1.05])),
                  color=alt.Color("Metode:N", scale=method_color(),
                                  legend=alt.Legend(orient="top")),
                  tooltip=["Label", "Metode", alt.Tooltip("mean:Q", format=".3f", title="F1"),
                           alt.Tooltip("std:Q", format=".3f", title="sd")])
              + base.mark_rule(strokeWidth=1.5).encode(y="lo:Q", y2="hi:Q"))
             .properties(height=380, title=f"F1 testing per skenario "
                                           f"({mc.Replikasi.nunique()} replikasi)"))
        st.dataframe(core.summarize_mc(mc, ("F1", "Precision", "Recall", "ROC_AUC", "Waktu_s")),
                     width="stretch")
        st.markdown('<div class="section-title">Uji Wilcoxon berpasangan</div>',
                    unsafe_allow_html=True)
        tests = []
        for a_, b_ in [("AE-SA", "AE-GA"), ("AE-SA", "AE standar"), ("AE-GA", "AE standar")]:
            for metric in ("F1", "Waktu_s"):
                try:
                    res = core.paired_test(mc, metric, a_, b_)
                except ValueError as err:
                    res = {"catatan": str(err)}
                p = res.get("p_value")
                tests.append({"Perbandingan": f"{a_} vs {b_}", "Metrik": metric, **res,
                              "Signifikan (5%)": "Ya" if p is not None and p < 0.05 else "Tidak"})
        st.dataframe(pd.DataFrame(tests).round(4), width="stretch", hide_index=True)
        st.caption("Pasangan = skenario × replikasi. Dengan sedikit pasangan, uji ini kurang "
                   "bertenaga; gunakan lebih banyak replikasi untuk hasil akhir.")
        st.download_button("⬇️ Unduh hasil Monte Carlo (CSV)", to_csv_bytes(mc),
                           "hasil_monte_carlo.csv", "text/csv")


st.markdown('<div class="footer">AnomalyAI · Final Project Komputasi Statistika Intensif · '
            'Data: simulasi & AI4I 2020 (Matzka, 2020; UCI Machine Learning Repository)</div>',
            unsafe_allow_html=True)
