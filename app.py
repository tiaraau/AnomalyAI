"""AnomalyAI | Dashboard deteksi anomali multivariat.
Jalankan: streamlit run app.py
"""
from pathlib import Path
import io
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve
import anomalyai_core as core

st.set_page_config(page_title="AnomalyAI | Multivariate Detection", page_icon="◈", layout="wide")

# ---------- visual style ----------
st.markdown("""
<style>
.block-container{padding-top:2rem;padding-bottom:2rem;max-width:1450px}
[data-testid="stSidebar"]{border-right:1px solid rgba(128,128,128,.18)}
.hero{padding:1.35rem 1.55rem;border:1px solid rgba(128,128,128,.22);border-radius:16px;
background:linear-gradient(115deg,rgba(40,90,150,.16),rgba(40,90,150,.025));margin-bottom:1.1rem}
.hero-kicker{font-size:.76rem;letter-spacing:.13em;text-transform:uppercase;opacity:.72;font-weight:700}
.hero-title{font-size:2rem;font-weight:750;line-height:1.15;margin:.35rem 0}
.hero-sub{opacity:.72;font-size:.95rem}
.metric-card{padding:1rem 1.05rem;border:1px solid rgba(128,128,128,.22);border-radius:13px;min-height:105px}
.metric-label{font-size:.78rem;opacity:.72;margin-bottom:.35rem}
.metric-value{font-size:1.65rem;font-weight:750;line-height:1.2}
.section-note{opacity:.7;font-size:.88rem}
.stButton>button{border-radius:9px;font-weight:650}
</style>
""", unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def simulated_data(sid, rep):
    data, _, _, _ = core.generate_data(sid, rep)
    return data

@st.cache_data(show_spinner=False)
def uploaded_data(raw, label_col):
    return core.load_csv(io.BytesIO(raw), label_col)

@st.cache_data(show_spinner=False)
def ai4i_data(raw):
    data, info = core.load_ai4i(io.BytesIO(raw))
    return data, info

def metric_card(label, value, note=""):
    st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="section-note">{note}</div></div>', unsafe_allow_html=True)

# ---------- sidebar controls ----------
with st.sidebar:
    st.markdown("## ◈ AnomalyAI")
    st.caption("Multivariate anomaly detection")
    st.divider()
    st.markdown("### 1 · Sumber data")
    source = st.radio("Pilih data", ["AI4I 2020", "Simulasi", "Unggah CSV"], index=0)
    data, label_col, data_info = None, "Label", {}
    if source == "AI4I 2020":
        default_path = Path(__file__).with_name("ai4i2020.csv")
        if default_path.exists():
            data, data_info = core.load_ai4i(default_path)
            st.success("Dataset AI4I 2020 berhasil dimuat.")
        else:
            up_ai = st.file_uploader("Unggah ai4i2020.csv", type="csv", key="ai4i")
            if up_ai:
                try:
                    data, data_info = ai4i_data(up_ai.getvalue())
                except Exception as e: st.error(str(e))
    elif source == "Simulasi":
        sid = st.selectbox("Skenario", list(core.SCENARIOS), index=5, format_func=core.scenario_label)
        rep = st.number_input("Replikasi data", 1, 1000, 1)
        data = simulated_data(sid, int(rep))
    else:
        label_col = st.text_input("Kolom label (0 normal, 1 anomali)", "Label")
        up = st.file_uploader("Unggah file CSV", type="csv", key="csv")
        if up:
            try: data = uploaded_data(up.getvalue(), label_col)
            except Exception as e: st.error(str(e))

    st.divider()
    st.markdown("### 2 · Pengaturan model")
    epochs = st.slider("Epoch training", 5, 100, 20, 5)
    batch_size = st.select_slider("Batch size", options=[16, 32, 64, 128], value=32)
    st.markdown("### 3 · Optimasi SA dan GA")
    budget = st.slider("Budget evaluasi per algoritma", 10, 200, 50, 10)
    seed = st.number_input("Seed algoritma", 0, 10000, int(core.SEED))
    with st.expander("Parameter Simulated Annealing"):
        T0 = st.number_input("Suhu awal (T₀)", .001, 1.0, .05, .01, format="%.3f")
        alpha = st.slider("Cooling rate (α)", .70, .99, .90, .01)
    with st.expander("Parameter Genetic Algorithm"):
        pop_size = st.slider("Ukuran populasi", 4, 30, 10)
        pc = st.slider("Probabilitas crossover", 0.0, 1.0, .8, .05)
        pm = st.slider("Probabilitas mutasi", 0.0, 1.0, .2, .05)
    warm = st.checkbox("Gunakan konfigurasi AE standar sebagai titik awal", True)
    run = st.button("▶ Jalankan analisis", type="primary", use_container_width=True,
                    disabled=data is None)
    st.caption("AE dilatih menggunakan observasi normal pada data training.")

# ---------- header ----------
st.markdown('''<div class="hero"><div class="hero-kicker">Final Project · Komputasi Statistika Intensif</div>
<div class="hero-title">AnomalyAI</div><div class="hero-sub">Deteksi anomali multivariat menggunakan Shallow Autoencoder dengan optimasi hyperparameter Simulated Annealing dan Genetic Algorithm.</div></div>''', unsafe_allow_html=True)

if data is None:
    st.info("Pilih sumber data pada panel kiri untuk memulai analisis.")
    st.stop()

try:
    D = core.prepare_data(data, seed=core.SEED, label_col=label_col)
except Exception as e:
    st.error(f"Data belum dapat diproses: {e}")
    st.stop()

n = len(data); p = D["p"]; n_anom = int((data[label_col] == 1).sum()); rate = n_anom/n*100
m1,m2,m3,m4 = st.columns(4)
with m1: metric_card("TOTAL OBSERVASI", f"{n:,}", "Jumlah baris data")
with m2: metric_card("VARIABEL PREDIKTOR", str(p), "Fitur yang digunakan")
with m3: metric_card("OBSERVASI ANOMALI", f"{n_anom:,}", f"Proporsi {rate:.2f}%")
with m4: metric_card("OBSERVASI NORMAL", f"{n-n_anom:,}", f"Proporsi {100-rate:.2f}%")

# run only when user requests; keep previous result for current data signature
sig = (source, tuple(data.columns), len(data), int(data[label_col].sum()))
if run:
    if budget < pop_size:
        st.error("Budget evaluasi harus minimal sama dengan ukuran populasi GA.")
    else:
        progress = st.progress(0, text="Menyiapkan optimasi...")
        total = 2*budget
        def callback(method, ev):
            offset = 0 if method == "SA" else budget
            done = offset + ev.n_eval
            progress.progress(min(done/total,1.0), text=f"{method}: evaluasi {ev.n_eval}/{ev.budget} · objektif terbaik {ev.best_obj:.4f}")
        try:
            with st.spinner("Melatih model dan menjalankan optimasi. Proses dapat memerlukan beberapa menit..."):
                results = core.compare_methods(D, budget=budget, epochs=epochs, batch_size=batch_size,
                    seed=int(seed), sa_params={"T0":T0,"alpha":alpha},
                    ga_params={"pop_size":pop_size,"pc":pc,"pm":pm}, callback=callback, warm_start=warm)
            st.session_state["anomalyai_results"] = results
            st.session_state["anomalyai_sig"] = sig
            progress.progress(1.0, text="Analisis selesai.")
            st.success("Optimasi dan evaluasi selesai.")
        except Exception as e:
            st.exception(e)

results = st.session_state.get("anomalyai_results") if st.session_state.get("anomalyai_sig") == sig else None

# ---------- tabs ----------
t1,t2,t3,t4 = st.tabs(["Ikhtisar data", "Optimasi hyperparameter", "Deteksi anomali", "Evaluasi model"])
with t1:
    left,right = st.columns([1,1.5])
    with left:
        st.subheader("Komposisi data")
        st.write(f"Sumber data: **{source}**")
        st.dataframe(core.split_summary(data, D, label_col), hide_index=True, use_container_width=True)
        st.caption("Training AE hanya menggunakan observasi normal. Data validasi digunakan untuk pemilihan threshold dan optimasi.")
    with right:
        st.subheader("Sebaran dua variabel")
        features = D["feature_names"]
        xcol,ycol = st.columns(2)
        fx=xcol.selectbox("Variabel X",features,index=0)
        fy=ycol.selectbox("Variabel Y",features,index=min(1,len(features)-1))
        fig,ax=plt.subplots(figsize=(7,4))
        for lab,name in [(0,"Normal"),(1,"Anomali")]:
            part=data[data[label_col]==lab]
            ax.scatter(part[fx],part[fy],s=15,alpha=.48,label=name)
        ax.set_xlabel(fx); ax.set_ylabel(fy); ax.legend(frameon=False); ax.grid(alpha=.18)
        st.pyplot(fig,use_container_width=True); plt.close(fig)
    with st.expander("Pratinjau data"):
        st.dataframe(data.head(15),use_container_width=True)

if results is None:
    for tab in (t2,t3,t4):
        with tab: st.info("Atur parameter di panel kiri, kemudian klik **Jalankan analisis**.")
else:
    with t2:
        st.subheader("Proses pencarian hyperparameter")
        fig,ax=plt.subplots(figsize=(9,4))
        for name,style in [("AE-SA","-"),("AE-GA","--")]:
            hist=results[name]["search"]["history"]
            ax.plot(hist["evaluasi"],hist["terbaik"],style,lw=2,label=f"{name} · terbaik")
            ax.scatter(hist["evaluasi"],hist["objektif"],s=18,alpha=.25)
        ax.axhline(1-results["AE standar"]["F1_val"],color="gray",ls=":",label="AE standar")
        ax.set_xlabel("Evaluasi fungsi objektif"); ax.set_ylabel("1 − F1 validasi")
        ax.grid(alpha=.2); ax.legend(frameon=False); st.pyplot(fig,use_container_width=True); plt.close(fig)
        rows=[]
        for name in ("AE-SA","AE-GA"):
            s=results[name]["search"]
            rows.append({"Metode":name,"Hyperparameter":core.theta_str(s["best_theta"]),
                         "Objektif terbaik":s["best_obj"],"Evaluasi":s["n_eval"],
                         "Waktu optimasi (detik)":s["time_s"]})
        st.dataframe(pd.DataFrame(rows).style.format(precision=4),hide_index=True,use_container_width=True)
        st.caption("Nilai objektif adalah 1 − F1 pada data validasi; semakin kecil semakin baik.")

    with t3:
        method=st.selectbox("Pilih model untuk melihat deteksi",core.METHODS,index=1)
        r=results[method]
        a,b=st.columns(2)
        with a:
            st.subheader("Reconstruction error")
            fig,ax=plt.subplots(figsize=(6,4))
            for lab,name in [(0,"Normal"),(1,"Anomali")]:
                ax.hist(r["test_errors"][D["y_test"]==lab],bins=28,alpha=.55,label=name)
            ax.axvline(r["tau"],color="black",ls="--",lw=2,label=f"Threshold {r['tau']:.3f}")
            ax.set_xlabel("Reconstruction error"); ax.set_ylabel("Frekuensi"); ax.legend(frameon=False); ax.grid(axis="y",alpha=.15)
            st.pyplot(fig,use_container_width=True); plt.close(fig)
        with b:
            st.subheader("Confusion matrix · testing")
            fig,ax=plt.subplots(figsize=(5,4))
            ConfusionMatrixDisplay.from_predictions(D["y_test"],r["test_errors"]>r["tau"],
                labels=[0,1],display_labels=["Normal","Anomali"],ax=ax,colorbar=False)
            ax.set_title(""); st.pyplot(fig,use_container_width=True); plt.close(fig)
        table=core.anomaly_table(data,D,r,label_col)
        st.subheader("Observasi dengan reconstruction error tertinggi")
        st.dataframe(table.head(20),hide_index=True,use_container_width=True)
        st.download_button("Unduh hasil deteksi (CSV)",table.to_csv(index=False),
            file_name=f"hasil_deteksi_{method.replace(' ','_')}.csv",mime="text/csv")

    with t4:
        st.subheader("Perbandingan performa pada data testing")
        summary=core.summary_table(results)
        st.dataframe(summary.style.format(precision=4),use_container_width=True)
        st.caption("Threshold ditentukan dari data validasi. Metrik performa dihitung pada data testing.")
        metric=st.selectbox("Metrik untuk dibandingkan",["F1","Precision","TPR","FPR","ROC_AUC","AP"],index=0)
        vals=summary[metric]
        fig,ax=plt.subplots(figsize=(8,3.8))
        bars=ax.bar(vals.index,vals.values)
        ax.set_ylabel(metric); ax.set_ylim(0,max(1.0,float(vals.max())*1.15)); ax.grid(axis="y",alpha=.2)
        for bar,v in zip(bars,vals.values): ax.text(bar.get_x()+bar.get_width()/2,v+.015,f"{v:.3f}",ha="center",fontsize=10)
        st.pyplot(fig,use_container_width=True); plt.close(fig)
        st.download_button("Unduh tabel perbandingan (CSV)",summary.to_csv(),
            file_name="perbandingan_anomalyai.csv",mime="text/csv")

st.divider()
st.caption("AnomalyAI · Shallow Autoencoder | Simulated Annealing | Genetic Algorithm")
