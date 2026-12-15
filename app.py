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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import ConfusionMatrixDisplay

import anomalyai_core as core

st.set_page_config(page_title="AnomalyAI", page_icon="📈", layout="wide")

AI4I_LOCAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "ai4i2020.csv")
COLORS = {"AE standar": "#8C8C8C", "AE-SA": "#1F77B4", "AE-GA": "#E07B39"}
METRIC_COLS = ["Precision", "Recall", "FPR", "F1", "ROC_AUC", "AP"]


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
        except OSError:                      # folder tidak bisa ditulis di server
            path = core.download_ai4i("/tmp/ai4i2020.csv")
    return core.load_ai4i(path, include_type)


@st.cache_data(show_spinner=False)
def get_uploaded(file_bytes, label_col):
    return core.load_csv(io.BytesIO(file_bytes), label_col)


def data_hash(df):
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=True).values.tobytes()).hexdigest()


def show_fig(fig):
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


def fmt_table(df):
    fmt = {c: "{:.4f}" for c in df.columns if df[c].dtype.kind == "f"}
    if "eta" in df.columns:
        fmt["eta"] = "{:.2e}"
    return df.style.format(fmt)


def to_csv_bytes(df, index=False):
    return df.to_csv(index=index).encode("utf-8")


# =============================================================================
# Sidebar: pengaturan
# =============================================================================
with st.sidebar:
    st.title("AnomalyAI")
    st.caption("Autoencoder + Simulated Annealing + Genetic Algorithm")

    st.header("1. Data")
    source = st.radio("Sumber data", ["Simulasi", "AI4I 2020", "CSV berlabel"],
                      help="CSV berlabel: semua kolom numerik + kolom label 0/1.")
    label_col, data, data_info = "Label", None, None

    if source == "Simulasi":
        sid = st.selectbox("Skenario", list(core.SCENARIOS), index=4,
                           format_func=core.scenario_label)
        rep = st.number_input("Replikasi (seed data)", 1, 1000, 1)
        data = get_simulated(sid, int(rep))
        data_name = f"Simulasi S{sid} (replikasi {int(rep)})"

    elif source == "AI4I 2020":
        include_type = st.checkbox("Sertakan Type (L/M/H) sebagai dummy", False)
        cara = st.radio("Ambil data dari", ["Unduh otomatis dari UCI", "Unggah ai4i2020.csv"],
                        horizontal=False)
        try:
            if cara.startswith("Unduh"):
                data, data_info = get_ai4i_from_uci(include_type)
            else:
                up = st.file_uploader("File ai4i2020.csv", type="csv")
                if up is not None:
                    data, data_info = get_ai4i_from_bytes(up.getvalue(), include_type)
        except Exception as err:             # jaringan gagal atau format salah
            st.error(f"Gagal memuat AI4I: {err}. Coba unggah file ai4i2020.csv secara manual.")
        data_name = "AI4I 2020 Predictive Maintenance"

    else:
        label_col = st.text_input("Nama kolom label (0 = normal, 1 = anomali)", "Label")
        up = st.file_uploader("File CSV", type="csv")
        if up is not None:
            try:
                data = get_uploaded(up.getvalue(), label_col)
            except ValueError as err:
                st.error(str(err))
        data_name = "CSV berlabel"

    st.header("2. Autoencoder")
    epochs = st.slider("Epoch per training", 5, 100, 20, 5,
                       help="Sama untuk AE standar, SA, dan GA agar perbandingan adil.")
    batch_size = st.select_slider("Batch size", [16, 32, 64, 128], 32)

    st.header("3. Optimasi")
    budget = st.slider("Budget evaluasi (sama untuk SA dan GA)", 10, 200, 20, 10,
                       help="Uji coba: 20. Hasil akhir: 50 atau lebih.")
    seed = int(st.number_input("Seed algoritma", 0, 10_000, core.SEED))
    warm = st.checkbox("Mulai dari konfigurasi AE standar (warm start)", True,
                       help="SA mulai dari (H=8, Z=2, η=0,001); GA memasukkannya ke populasi awal.")
    with st.expander("Parameter SA"):
        T0 = st.number_input("Suhu awal T₀", 0.001, 1.0, 0.05, 0.01, format="%.3f")
        alpha = st.slider("Laju pendinginan α", 0.70, 0.99, 0.90, 0.01)
    with st.expander("Parameter GA"):
        pop_size = st.slider("Ukuran populasi", 4, 30, 10)
        pc = st.slider("Peluang crossover", 0.0, 1.0, 0.8, 0.05)
        pm = st.slider("Peluang mutasi", 0.0, 1.0, 0.2, 0.05)

    run = st.button("▶ Jalankan analisis", type="primary", width="stretch",
                    disabled=data is None)

SA_PARAMS = {"T0": T0, "alpha": alpha}
GA_PARAMS = {"pop_size": pop_size, "pc": pc, "pm": pm}

# =============================================================================
# Data dan preprocessing
# =============================================================================
st.title("AnomalyAI: Deteksi Anomali Multivariat")
st.caption("Shallow Autoencoder dengan optimasi hyperparameter Simulated Annealing (SA) "
           "dan Genetic Algorithm (GA). Final Project Komputasi Statistika Intensif.")

if data is None:
    st.info("Pilih sumber data di panel kiri untuk memulai.")
    st.stop()

try:
    D = core.prepare_data(data, seed=core.SEED, label_col=label_col)
except ValueError as err:
    st.error(str(err))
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
    bar = st.progress(0.0, text="Menyiapkan...")
    offset = {"SA": 0, "GA": budget}

    def callback(method, ev):
        done = offset[method] + ev.n_eval
        bar.progress(min(done / (2 * budget), 1.0),
                     text=f"{method}: evaluasi {ev.n_eval}/{ev.budget} · "
                          f"objektif terbaik {ev.best_obj:.4f}")

    results = core.compare_methods(D, budget=budget, epochs=epochs, batch_size=batch_size,
                                   seed=seed, sa_params=SA_PARAMS, ga_params=GA_PARAMS,
                                   callback=callback, warm_start=warm)
    bar.empty()
    st.session_state["results"] = results
    st.session_state["results_key"] = config_key
    st.session_state["results_name"] = data_name

results = st.session_state.get("results")
stale = results is not None and st.session_state.get("results_key") != config_key
if stale:
    st.warning("Data atau pengaturan berubah sejak analisis terakhir. Tekan **Jalankan analisis** "
               "untuk memperbarui. Hasil di bawah adalah hasil analisis sebelumnya "
               f"({st.session_state.get('results_name')}).")
    results = None

tabs = st.tabs(["📖 Tentang", "1–2 · Data", "3–4 · Optimasi", "5 · Evaluasi",
                "6 · Deteksi anomali", "7 · Analisis lanjutan", "8 · Kesimpulan"])

# ----------------------------------------------------------------------------- Tentang
with tabs[0]:
    st.subheader("Alur project")
    st.markdown("""
1. **Persiapan data** – data simulasi (9 skenario: proporsi anomali × besar pergeseran rata-rata)
   dan data benchmark AI4I 2020 (UCI).
2. **Preprocessing** – pemilihan fitur numerik, pembagian stratified 60/20/20, standardisasi
   yang di-fit hanya pada data training normal.
3. **Shallow Autoencoder** – arsitektur *p → H → Z → H → p*, dilatih **hanya dengan data normal**.
   Skor anomali = reconstruction error; threshold dipilih di data validasi (maksimum F1).
4. **Optimasi hyperparameter (H, Z, η)** – fungsi objektif *1 − F1 validasi*, budget evaluasi sama:
   **4A** Simulated Annealing, **4B** Genetic Algorithm.
5. **Evaluasi** – Precision, Recall, F1, FPR, ROC-AUC, AP, confusion matrix, dan waktu komputasi
   pada data testing.
6. **Deteksi anomali** – distribusi error, threshold, dan daftar kandidat anomali.
7. **Analisis lanjutan** – sensitivitas parameter SA/GA, replikasi Monte Carlo, uji Wilcoxon.
8. **Kesimpulan** – ringkasan otomatis dari hasil yang sedang ditampilkan.
""")
    st.subheader("Cara memakai")
    st.markdown("""
* Pilih sumber data, atur parameter di panel kiri, lalu tekan **Jalankan analisis**.
* Data testing **tidak pernah** dipakai saat pencarian; hyperparameter dan threshold dipilih di validasi.
* SA dan GA bersifat acak: untuk kesimpulan, gunakan Monte Carlo di tab *Analisis lanjutan*.
* AI4I 2020 berukuran 10.000 baris, sehingga satu analisis jauh lebih lama daripada data simulasi.
""")
    st.subheader("Ruang pencarian hyperparameter")
    st.table(pd.DataFrame({
        "Hyperparameter": ["H (hidden neuron)", "Z (bottleneck)", "η (learning rate)"],
        "Ruang pencarian": ["4 – 16 (bilangan bulat)", "1 – min(4, p − 1, H − 1)",
                            "10⁻⁴ – 10⁻¹ (skala log)"],
        "AE standar": ["8", "2", "0,001"]}).set_index("Hyperparameter"))

# ----------------------------------------------------------------------------- Data
with tabs[1]:
    st.subheader(data_name)
    y = data[label_col].to_numpy()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Observasi", f"{len(data):,}".replace(",", "."))
    c2.metric("Variabel", D["p"])
    c3.metric("Anomali", int(y.sum()))
    c4.metric("Proporsi anomali", f"{y.mean():.2%}")
    if data_info:
        with st.expander("Ringkasan pembacaan AI4I"):
            st.json(data_info)
            st.caption("Kolom UDI, Product ID, dan mode kegagalan (TWF, HDF, PWF, OSF, RNF) "
                       "dibuang; mode kegagalan adalah bagian dari label (mencegah kebocoran).")

    left, right = st.columns([1, 1.4])
    with left:
        st.markdown("**Pembagian data (stratified 60/20/20)**")
        st.dataframe(core.split_summary(data, D, label_col), hide_index=True,
                     width="stretch")
        st.markdown("**Rata-rata per kelas**")
        st.dataframe(data.groupby(label_col).mean(numeric_only=True).round(3),
                     width="stretch")
        st.markdown("**Cek standardisasi data training** (rata-rata ≈ 0, simpangan baku ≈ 1)")
        st.dataframe(pd.DataFrame({"mean": D["X_train"].mean(0), "sd": D["X_train"].std(0)},
                                  index=D["feature_names"]).round(3), width="stretch")
    with right:
        feats = D["feature_names"]
        a, b = st.columns(2)
        fx = a.selectbox("Sumbu X", feats, index=0)
        fy = b.selectbox("Sumbu Y", feats, index=min(1, len(feats) - 1))
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        for lab, name, col in [(0, "Normal", "#8C8C8C"), (1, "Anomali", "#D62728")]:
            d = data[data[label_col] == lab]
            ax.scatter(d[fx], d[fy], s=8 if lab == 0 else 14, alpha=0.45, label=name, c=col)
        ax.set(xlabel=fx, ylabel=fy, title="Sebaran data menurut label")
        ax.legend()
        show_fig(fig)
    with st.expander("Lihat 20 baris pertama"):
        st.dataframe(data.head(20), width="stretch")

# ----------------------------------------------------------------------------- belum dijalankan
if results is None:
    for t in tabs[2:]:
        with t:
            st.info("Tekan **▶ Jalankan analisis** di panel kiri.")
            if t is tabs[5]:
                st.caption("Monte Carlo di tab ini bisa dijalankan setelah analisis utama.")
    st.stop()

# ----------------------------------------------------------------------------- Optimasi
with tabs[2]:
    st.subheader("Kurva konvergensi")
    fig, ax = plt.subplots(figsize=(9, 4))
    for name, style in [("AE-SA", "-"), ("AE-GA", "--")]:
        h = results[name]["search"]["history"]
        ax.plot(h["evaluasi"], h["terbaik"], style, color=COLORS[name], lw=2,
                label=f"{name} (terbaik sejauh ini)")
        ax.scatter(h["evaluasi"], h["objektif"], s=14, alpha=0.35, color=COLORS[name])
    ax.axhline(1 - results["AE standar"]["F1_val"], color=COLORS["AE standar"], ls=":",
               label="AE standar")
    ax.set(xlabel="Evaluasi fungsi objektif", ylabel="1 − F1 validasi",
           title="Garis = objektif terbaik sejauh ini, titik = kandidat yang dievaluasi")
    ax.legend()
    show_fig(fig)

    rows = []
    for name in ("AE-SA", "AE-GA"):
        s = results[name]["search"]
        info = {k: v for k, v in s["info"].items() if k != "suhu"}
        rows.append({"Metode": name, "Hyperparameter terbaik": core.theta_str(s["best_theta"]),
                     "Objektif terbaik": s["best_obj"], "F1 validasi": 1 - s["best_obj"],
                     "Evaluasi": s["n_eval"], "Dari cache": s["cache_hits"],
                     "Waktu (s)": s["time_s"],
                     "Info": ", ".join(f"{k} = {v:.3g}" if isinstance(v, float) else f"{k} = {v}"
                                       for k, v in info.items())})
    st.dataframe(fmt_table(pd.DataFrame(rows).set_index("Metode")), width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**4A · Simulated Annealing: suhu per evaluasi**")
        temps = results["AE-SA"]["search"]["info"]["suhu"]
        fig, ax = plt.subplots(figsize=(5.5, 3.2))
        ax.plot(range(1, len(temps) + 1), temps, color=COLORS["AE-SA"])
        ax.set(xlabel="Evaluasi", ylabel="Suhu T", yscale="log")
        show_fig(fig)
    with c2:
        st.markdown("**Kandidat yang dievaluasi (H dan η)**")
        fig, ax = plt.subplots(figsize=(5.5, 3.2))
        for name in ("AE-SA", "AE-GA"):
            h = results[name]["search"]["history"]
            ax.scatter(h["H"], h["eta"], s=18, alpha=0.5, color=COLORS[name], label=name)
        ax.set(xlabel="H (hidden neuron)", ylabel="η", yscale="log")
        ax.legend()
        show_fig(fig)
    with st.expander("Riwayat evaluasi lengkap"):
        hist = pd.concat({n: results[n]["search"]["history"] for n in ("AE-SA", "AE-GA")},
                         names=["Metode", "i"]).reset_index(level=0)
        st.dataframe(hist, width="stretch", hide_index=True)
        st.download_button("Unduh riwayat (CSV)", to_csv_bytes(hist),
                           "riwayat_optimasi.csv", "text/csv")

# ----------------------------------------------------------------------------- Evaluasi
summary = core.summary_table(results)
with tabs[3]:
    st.subheader("Perbandingan model pada data testing")
    best_f1 = summary["F1"].idxmax()
    c = st.columns(3)
    for col, name in zip(c, core.METHODS):
        m = results[name]["metrics"]
        delta = None if name == "AE standar" else \
            f"{m['F1'] - results['AE standar']['metrics']['F1']:+.3f} vs AE standar"
        col.metric(f"F1 · {name}", f"{m['F1']:.3f}", delta)
    st.dataframe(fmt_table(summary), width="stretch")
    st.caption("Hyperparameter dan threshold dipilih pada data validasi; semua metrik dihitung "
               "pada data testing, kecuali Objektif_val (= 1 − F1 validasi).")
    st.download_button("Unduh tabel perbandingan (CSV)", to_csv_bytes(summary, index=True),
                       "hasil_perbandingan.csv", "text/csv")

    c1, c2 = st.columns([1.2, 1])
    with c1:
        met = ["Precision", "Recall", "F1", "ROC_AUC"]
        fig, ax = plt.subplots(figsize=(6.5, 3.8))
        w = 0.26
        for i, name in enumerate(core.METHODS):
            ax.bar(np.arange(len(met)) + (i - 1) * w, summary.loc[name, met], w,
                   label=name, color=COLORS[name])
        ax.set_xticks(np.arange(len(met)), met)
        ax.set(ylim=(0, 1.05), ylabel="Nilai", title="Metrik data testing")
        ax.legend(loc="lower right", fontsize=8)
        show_fig(fig)
    with c2:
        fig, ax = plt.subplots(figsize=(5, 3.8))
        ax.barh(list(core.METHODS), summary.loc[list(core.METHODS), "Waktu_total_s"],
                color=[COLORS[m] for m in core.METHODS])
        ax.set(xlabel="Detik", title="Waktu komputasi total")
        show_fig(fig)

    st.markdown("**Confusion matrix data testing**")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, name in zip(axes, core.METHODS):
        r = results[name]
        ConfusionMatrixDisplay.from_predictions(
            D["y_test"], (r["test_errors"] > r["tau"]).astype(int), labels=[0, 1],
            display_labels=["Normal", "Anomali"], ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(f"{name}\nF1 = {r['metrics']['F1']:.3f}")
    plt.tight_layout()
    show_fig(fig)

# ----------------------------------------------------------------------------- Deteksi
with tabs[4]:
    method = st.selectbox("Model", core.METHODS, index=list(core.METHODS).index(best_f1))
    r = results[method]
    pred = (r["test_errors"] > r["tau"]).astype(int)
    yt = D["y_test"]
    c = st.columns(4)
    c[0].metric("Terdeteksi benar (TP)", int(((pred == 1) & (yt == 1)).sum()))
    c[1].metric("Alarm palsu (FP)", int(((pred == 1) & (yt == 0)).sum()))
    c[2].metric("Terlewat (FN)", int(((pred == 0) & (yt == 1)).sum()))
    c[3].metric("Threshold τ", f"{r['tau']:.4f}")

    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(6, 4))
        bins = np.linspace(r["test_errors"].min(), r["test_errors"].max(), 35)
        for lab, name, col in [(0, "Normal", "#8C8C8C"), (1, "Anomali", "#D62728")]:
            ax.hist(r["test_errors"][yt == lab], bins=bins, alpha=0.6, label=name, color=col)
        ax.axvline(r["tau"], ls="--", color="black", label=f"Threshold = {r['tau']:.3f}")
        ax.set(xlabel="Reconstruction error", ylabel="Frekuensi",
               title="Distribusi error data testing")
        ax.legend()
        show_fig(fig)
    with c2:
        feats = D["feature_names"]
        a, b = st.columns(2)
        gx = a.selectbox("Sumbu X ", feats, index=0)
        gy = b.selectbox("Sumbu Y ", feats, index=min(1, len(feats) - 1))
        test_df = data.reset_index(drop=True).loc[D["test_ids"]]
        kind = np.where((pred == 1) & (yt == 1), "TP", np.where((pred == 1) & (yt == 0), "FP",
                        np.where((pred == 0) & (yt == 1), "FN", "TN")))
        fig, ax = plt.subplots(figsize=(6, 4))
        for k, col, mk, sz in [("TN", "#C7C7C7", "o", 10), ("TP", "#2CA02C", "o", 30),
                               ("FP", "#E07B39", "^", 40), ("FN", "#D62728", "x", 45)]:
            m = kind == k
            ax.scatter(test_df[gx].to_numpy()[m], test_df[gy].to_numpy()[m], s=sz, c=col,
                       marker=mk, label=f"{k} ({int(m.sum())})", alpha=0.8)
        ax.set(xlabel=gx, ylabel=gy, title="Hasil deteksi pada data testing")
        ax.legend(fontsize=8)
        show_fig(fig)

    table = core.anomaly_table(data, D, r, label_col)
    st.markdown("**Kandidat anomali (reconstruction error terbesar)**")
    n_show = st.slider("Jumlah baris", 10, 100, 20, 10)
    st.dataframe(table.head(n_show), width="stretch", hide_index=True)
    st.download_button("Unduh hasil deteksi data testing (CSV)", to_csv_bytes(table),
                       f"hasil_deteksi_{method.replace(' ', '_')}.csv", "text/csv")

# ----------------------------------------------------------------------------- Analisis lanjutan
with tabs[5]:
    sec = (results["AE standar"]["train_s"] + 0.02)
    st.caption(f"Perkiraan waktu satu evaluasi pada data ini: ±{sec:.2f} detik.")

    st.subheader("6.1 Sensitivitas parameter algoritma")
    st.markdown("Satu parameter diubah, parameter lain tetap, diulang dengan beberapa seed "
                "pada data yang sedang dipakai.")
    c1, c2, c3 = st.columns(3)
    alphas = c1.multiselect("Nilai α (SA)", [0.70, 0.80, 0.85, 0.90, 0.95, 0.99],
                            [0.80, 0.90, 0.95])
    pms = c2.multiselect("Nilai p_m (GA)", [0.05, 0.10, 0.20, 0.30, 0.40, 0.60],
                         [0.05, 0.20, 0.40])
    n_seed = c3.slider("Jumlah seed", 1, 5, 3)
    est = (len(alphas) + len(pms)) * n_seed * (budget + 1) * sec
    if st.button(f"Jalankan sensitivitas (±{est / 60:.1f} menit)", disabled=budget < pop_size):
        bar = st.progress(0.0, text="Menjalankan...")
        seeds = tuple(range(1, n_seed + 1))
        parts, total = [], len(alphas) + len(pms)

        def cb_factory(i):
            def cb(k, n, msg):
                bar.progress(min((i + k / max(n, 1)) / total, 1.0), text=msg)
            return cb

        i = 0
        for v_list, method, param, base in [(alphas, "SA", "alpha", SA_PARAMS),
                                            (pms, "GA", "pm", GA_PARAMS)]:
            for v in sorted(v_list):
                parts.append(core.sensitivity_analysis(
                    D, method, param, [v], seeds=seeds, budget=budget, epochs=epochs,
                    batch_size=batch_size, base_params=base, warm_start=warm,
                    callback=cb_factory(i)))
                i += 1
        bar.empty()
        st.session_state["sens"] = pd.concat(parts, ignore_index=True)
        st.session_state["sens_key"] = config_key
    sens = st.session_state.get("sens")
    if sens is not None and st.session_state.get("sens_key") == config_key:
        agg = sens.groupby(["Metode", "Parameter", "Nilai"])[
            ["Objektif_val", "F1_test", "Waktu_s"]].agg(["mean", "std"]).round(4)
        st.dataframe(agg, width="stretch")
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
        for ax, (m, lab) in zip(axes, [("SA", "α (SA)"), ("GA", "p_m (GA)")]):
            d = sens[sens.Metode == m]
            if d.empty:
                ax.set_visible(False)
                continue
            g = d.groupby("Nilai")["Objektif_val"]
            ax.errorbar(g.mean().index, g.mean(), yerr=g.std().fillna(0), marker="o",
                        capsize=4, color=COLORS[f"AE-{m}"])
            ax.scatter(d["Nilai"], d["Objektif_val"], alpha=0.4, s=15, color=COLORS[f"AE-{m}"])
            ax.set(xlabel=lab, ylabel="1 − F1 validasi terbaik", title=f"Sensitivitas {lab}")
        plt.tight_layout()
        show_fig(fig)
        st.download_button("Unduh hasil sensitivitas (CSV)", to_csv_bytes(sens),
                           "hasil_sensitivitas.csv", "text/csv")

    st.divider()
    st.subheader("6.2 Replikasi Monte Carlo (data simulasi)")
    st.markdown("Setiap skenario × replikasi: data dibangkitkan ulang, lalu AE standar, AE-SA, "
                "dan AE-GA dijalankan pada pembagian data yang sama. Memakai pengaturan "
                "epoch, budget, dan parameter SA/GA dari panel kiri.")
    c1, c2 = st.columns([2, 1])
    scen = c1.multiselect("Skenario", list(core.SCENARIOS), list(core.SCENARIOS),
                          format_func=lambda s: f"S{s}")
    n_rep = c2.slider("Replikasi per skenario", 1, 10, 3)
    sec_sim = 0.2 * epochs / 20
    est = len(scen) * n_rep * (2 * budget + 3) * sec_sim
    if st.button(f"Jalankan Monte Carlo (±{est / 60:.0f} menit)",
                 disabled=not scen or budget < pop_size):
        bar = st.progress(0.0, text="Menjalankan...")
        mc = core.run_monte_carlo(
            scenarios=scen, reps=range(1, n_rep + 1), budget=budget, epochs=epochs,
            batch_size=batch_size, sa_params=SA_PARAMS, ga_params=GA_PARAMS,
            warm_start=warm, out_csv=None, verbose=False,
            callback=lambda k, n, msg: bar.progress(k / n, text=f"{k}/{n} · {msg}"))
        bar.empty()
        st.session_state["mc"] = mc
    mc = st.session_state.get("mc")
    if mc is not None and len(mc):
        n_rep_done = mc.Replikasi.nunique()
        pv = mc.pivot_table(index="Skenario", columns="Metode", values="F1", aggfunc="mean")
        sd = mc.pivot_table(index="Skenario", columns="Metode", values="F1", aggfunc="std")
        pv = pv.reindex(columns=list(core.METHODS))
        sd = sd.reindex(index=pv.index, columns=list(core.METHODS)).fillna(0)
        fig, ax = plt.subplots(figsize=(10, 3.8))
        w = 0.26
        for i, name in enumerate(core.METHODS):
            ax.bar(np.arange(len(pv)) + (i - 1) * w, pv[name], w, yerr=sd[name], capsize=2,
                   label=name, color=COLORS[name])
        ax.set_xticks(np.arange(len(pv)),
                      [f"S{s}\nε={core.SCENARIOS[s]['eps']:.0%}, δ={core.SCENARIOS[s]['delta']}"
                       for s in pv.index], fontsize=8)
        ax.set(ylabel="F1 testing (rata-rata ± sd)", ylim=(0, 1.05),
               title=f"F1 testing per skenario ({n_rep_done} replikasi)")
        ax.legend(loc="lower right", fontsize=8)
        show_fig(fig)
        st.dataframe(core.summarize_mc(mc, ("F1", "Precision", "Recall", "ROC_AUC", "Waktu_s")),
                     width="stretch")
        st.markdown("**Uji Wilcoxon berpasangan** (pasangan = skenario × replikasi)")
        tests = []
        for a_, b_ in [("AE-SA", "AE-GA"), ("AE-SA", "AE standar"), ("AE-GA", "AE standar")]:
            for metric in ("F1", "Waktu_s"):
                try:
                    res = core.paired_test(mc, metric, a_, b_)
                except ValueError as err:
                    res = {"catatan": str(err)}
                tests.append({"Perbandingan": f"{a_} vs {b_}", "Metrik": metric, **res})
        st.dataframe(pd.DataFrame(tests).round(4), width="stretch", hide_index=True)
        st.caption("p-value < 0,05: perbedaan signifikan pada taraf 5%. Dengan sedikit pasangan, "
                   "uji ini kurang bertenaga; gunakan lebih banyak replikasi untuk hasil akhir.")
        st.download_button("Unduh hasil Monte Carlo (CSV)", to_csv_bytes(mc),
                           "hasil_monte_carlo.csv", "text/csv")

# ----------------------------------------------------------------------------- Kesimpulan
with tabs[6]:
    st.subheader(f"Ringkasan hasil: {st.session_state.get('results_name', data_name)}")
    base, sa_r, ga_r = (results[m] for m in core.METHODS)
    lines = [
        f"- **AE standar** (H=8, Z=2, η=0,001): F1 testing **{base['metrics']['F1']:.3f}**, "
        f"Recall {base['metrics']['Recall']:.3f}, Precision {base['metrics']['Precision']:.3f}.",
        f"- **AE-SA** ({core.theta_str(sa_r['theta'])}): F1 testing **{sa_r['metrics']['F1']:.3f}** "
        f"({sa_r['metrics']['F1'] - base['metrics']['F1']:+.3f} terhadap AE standar), "
        f"waktu {sa_r['time_s']:.1f} detik.",
        f"- **AE-GA** ({core.theta_str(ga_r['theta'])}): F1 testing **{ga_r['metrics']['F1']:.3f}** "
        f"({ga_r['metrics']['F1'] - base['metrics']['F1']:+.3f} terhadap AE standar), "
        f"waktu {ga_r['time_s']:.1f} detik.",
        f"- F1 testing tertinggi pada run ini: **{best_f1}**.",
    ]
    val_gain = [m for m in ("AE-SA", "AE-GA")
                if results[m]["F1_val"] > base["F1_val"] and
                results[m]["metrics"]["F1"] < base["metrics"]["F1"]]
    if val_gain:
        lines.append(f"- {' dan '.join(val_gain)} lebih baik di **validasi** tetapi tidak di "
                     "**testing**: indikasi hyperparameter *overfit* pada data validasi.")
    st.markdown("\n".join(lines))
    mc = st.session_state.get("mc")
    if mc is not None and len(mc):
        m_f1 = mc.groupby("Metode")["F1"].agg(["mean", "std"])
        st.markdown("**Monte Carlo** (rata-rata F1 testing ± sd, semua skenario): " +
                    "; ".join(f"{k} {v['mean']:.3f} ± {v['std']:.3f}" for k, v in m_f1.iterrows()))
    st.info("Hasil satu run dipengaruhi keacakan SA/GA dan ukuran data testing. Untuk laporan, "
            "ambil kesimpulan dari Monte Carlo (rata-rata, simpangan baku, uji Wilcoxon).")
    st.markdown("""
**Kerangka kesimpulan untuk laporan**
1. Apakah tuning (SA/GA) meningkatkan F1 testing dibanding AE standar, dan berapa biaya waktunya?
2. SA vs GA: mana yang lebih tinggi rata-rata F1-nya, lebih stabil, dan lebih cepat? Signifikan?
3. Bagaimana kinerja berubah menurut besar pergeseran δ dan proporsi anomali ε?
4. Seberapa sensitif hasil terhadap α (SA) dan p_m (GA)?
5. Apakah pola pada data simulasi juga terlihat pada AI4I 2020?
""")
