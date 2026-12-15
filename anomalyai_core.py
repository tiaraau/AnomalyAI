"""
AnomalyAI - modul inti
======================
Final Project Komputasi Statistika Intensif (Topik B).

Isi modul:
  1. Pembangkitan data simulasi (9 skenario), data benchmark AI4I 2020,
     dan pembacaan data CSV berlabel
  2. Pembagian data (training normal / validasi / testing) dan standardisasi
  3. Shallow Autoencoder (PyTorch) dan reconstruction error
  4. Pemilihan threshold (maksimum F1 validasi) dan metrik evaluasi
  5. Ruang pencarian hyperparameter dan fungsi objektif 1 - F1 validasi
  6. Simulated Annealing (SA) dan Genetic Algorithm (GA) dengan budget evaluasi yang sama
  7. Perbandingan AE standar vs AE-SA vs AE-GA
  8. Analisis sensitivitas parameter dan replikasi Monte Carlo

Modul yang sama dipakai oleh notebook dan dashboard Streamlit (app.py),
sehingga hasil keduanya konsisten. Semua metode memakai jumlah epoch yang sama.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (confusion_matrix, precision_score, recall_score,
                             f1_score, roc_auc_score, average_precision_score)

SEED = 123
torch.set_num_threads(1)

METHODS = ("AE standar", "AE-SA", "AE-GA")


# =============================================================================
# 1. Data
# =============================================================================
SCENARIOS = {sid: {"eps": (0.05, 0.10, 0.20)[(sid - 1) // 3],
                   "delta": (1, 2, 3)[(sid - 1) % 3]}
             for sid in range(1, 10)}


def scenario_label(sid):
    s = SCENARIOS[sid]
    return f"S{sid}: anomali {s['eps']:.0%}, pergeseran δ = {s['delta']}"


def generate_data(sid=5, rep=1, seed=SEED, n=1000, p=5, rho=0.5):
    """Data normal multivariat X = mu0 + L Z (LL^T = Sigma, korelasi rho antarvariabel).

    Anomali memakai kovarians yang sama, tetapi rata-rata dua variabel pertama
    bergeser sebesar delta (mean shift). Label 1 menandai asal distribusi anomali.
    """
    if sid not in SCENARIOS or rep < 1:
        raise ValueError("Skenario 1-9; replikasi minimal 1.")
    eps, delta = SCENARIOS[sid]["eps"], SCENARIOS[sid]["delta"]
    mu0 = np.zeros(p)
    Sigma = (1 - rho) * np.eye(p) + rho * np.ones((p, p))
    L = np.linalg.cholesky(Sigma)
    shift = np.zeros(p)
    shift[:2] = 1.0
    mua = mu0 + delta * shift
    rng = np.random.default_rng(np.random.SeedSequence([seed, sid, rep]))
    na = round(n * eps)
    X0 = rng.standard_normal((n - na, p)) @ L.T + mu0
    Xa = rng.standard_normal((na, p)) @ L.T + mua
    X = np.vstack([X0, Xa])
    y = np.r_[np.zeros(n - na, dtype=int), np.ones(na, dtype=int)]
    order = rng.permutation(n)
    data = pd.DataFrame(X[order], columns=[f"X{k}" for k in range(1, p + 1)])
    data["Label"] = y[order]
    return data, Sigma, eps, delta


def load_csv(path_or_buffer, label_col="Label"):
    """Membaca data riil berlabel: semua kolom selain label harus numerik, label 0/1."""
    data = pd.read_csv(path_or_buffer)
    if label_col not in data.columns:
        raise ValueError(f"Kolom label '{label_col}' tidak ditemukan.")
    features = data.drop(columns=label_col)
    non_numeric = features.columns[~features.dtypes.apply(pd.api.types.is_numeric_dtype)]
    if len(non_numeric):
        raise ValueError(f"Kolom bukan numerik: {list(non_numeric)}")
    data = data.dropna().reset_index(drop=True)
    return data


AI4I_FEATURES = {"Air temperature [K]": "Air_temp",
                 "Process temperature [K]": "Process_temp",
                 "Rotational speed [rpm]": "Rot_speed",
                 "Torque [Nm]": "Torque",
                 "Tool wear [min]": "Tool_wear"}
AI4I_FAILURE_MODES = ["TWF", "HDF", "PWF", "OSF", "RNF"]


AI4I_URL = ("https://archive.ics.uci.edu/static/public/601/"
            "ai4i+2020+predictive+maintenance+dataset.zip")


def download_ai4i(dest="data/ai4i2020.csv", url=AI4I_URL, timeout=60):
    """Mengunduh arsip AI4I 2020 dari UCI dan menyimpan ai4i2020.csv ke dest."""
    import io
    import urllib.request
    import zipfile
    folder = os.path.dirname(dest)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        names = [n for n in z.namelist() if n.lower().endswith("ai4i2020.csv")]
        if not names:
            raise ValueError(f"ai4i2020.csv tidak ditemukan di arsip: {z.namelist()}")
        with z.open(names[0]) as src, open(dest, "wb") as dst:
            dst.write(src.read())
    return dest


def load_ai4i(path_or_buffer, include_type=False):
    """Membaca AI4I 2020 Predictive Maintenance Dataset (UCI, file ai4i2020.csv).

    Fitur: lima variabel proses numerik (p = 5). Label anomali = kolom 'Machine failure'.
    UDI dan Product ID dibuang (hanya pengenal). TWF, HDF, PWF, OSF, RNF dibuang karena
    merupakan mode kegagalan, yaitu bagian dari label; memakainya sebagai fitur = kebocoran label.
    include_type=True menambahkan kolom Type (L/M/H) sebagai dummy Type_M dan Type_H.
    """
    raw = pd.read_csv(path_or_buffer)
    raw.columns = [c.strip().lstrip("\ufeff") for c in raw.columns]
    missing = [c for c in list(AI4I_FEATURES) + ["Machine failure"] if c not in raw.columns]
    if missing:
        raise ValueError(f"Kolom AI4I tidak ditemukan: {missing}. Periksa file ai4i2020.csv.")
    data = raw[list(AI4I_FEATURES)].rename(columns=AI4I_FEATURES).astype(float)
    if include_type:
        if "Type" not in raw.columns:
            raise ValueError("Kolom Type tidak ditemukan.")
        for t in ("M", "H"):
            data[f"Type_{t}"] = (raw["Type"] == t).astype(float)
    data["Label"] = raw["Machine failure"].astype(int)
    before = len(data)
    data = data.dropna().reset_index(drop=True)
    info = {"baris_awal": before, "baris_akhir": len(data),
            "baris_duplikat": int(data.duplicated().sum()),
            "normal": int((data.Label == 0).sum()), "anomali": int(data.Label.sum())}
    modes = [m for m in AI4I_FAILURE_MODES if m in raw.columns]
    if modes:
        any_mode = raw[modes].max(axis=1)
        info["failure_tanpa_mode"] = int(((raw["Machine failure"] == 1) & (any_mode == 0)).sum())
        info["mode_tanpa_failure"] = int(((raw["Machine failure"] == 0) & (any_mode == 1)).sum())
    return data, info


# =============================================================================
# 2. Pembagian data dan standardisasi
# =============================================================================
def prepare_data(data, seed=SEED, label_col="Label"):
    """Split stratified 60/20/20; AE hanya dilatih pada observasi normal di pool training.

    Semua observasi dibagi terlebih dahulu agar validasi dan testing mempertahankan
    prevalensi kelas. Anomali yang masuk pool training tidak dipakai untuk melatih AE.
    StandardScaler di-fit hanya pada observasi normal training.
    """
    data = data.reset_index(drop=True).copy()
    if label_col not in data.columns:
        raise ValueError(f"Kolom label '{label_col}' tidak ditemukan.")
    y = data[label_col].to_numpy().astype(int)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Label harus memuat dua kelas: 0 (normal) dan 1 (anomali).")
    counts = np.bincount(y, minlength=2)
    if counts.min() < 5 or counts[0] < 10:
        raise ValueError("Data terlalu sedikit untuk split stratified 60/20/20.")

    ids = np.arange(len(data))
    train_pool, rest = train_test_split(
        ids, test_size=0.40, random_state=seed, stratify=y
    )
    val_ids, test_ids = train_test_split(
        rest, test_size=0.50, random_state=seed + 1, stratify=y[rest]
    )
    train_ids = train_pool[y[train_pool] == 0]

    # Pastikan seluruh indeks saling lepas dan mencakup seluruh observasi.
    assert len(set(train_pool) | set(val_ids) | set(test_ids)) == len(data)
    assert not (set(train_pool) & set(val_ids))
    assert not (set(train_pool) & set(test_ids))
    assert not (set(val_ids) & set(test_ids))
    assert np.all(y[train_ids] == 0)

    feature_data = data.drop(columns=label_col)
    if not all(np.issubdtype(dtype, np.number) for dtype in feature_data.dtypes):
        raise ValueError("Semua variabel prediktor harus numerik.")
    X = feature_data.to_numpy(dtype=float)
    if not np.isfinite(X).all():
        raise ValueError("Data prediktor mengandung nilai hilang atau tak hingga.")

    scaler = StandardScaler().fit(X[train_ids])
    def transform(index):
        return scaler.transform(X[index]).astype(np.float32)

    return {
        "X_train": transform(train_ids),
        "X_val": transform(val_ids),
        "X_test": transform(test_ids),
        "y_val": y[val_ids],
        "y_test": y[test_ids],
        "train_ids": train_ids,
        "train_pool_ids": train_pool,
        "val_ids": val_ids,
        "test_ids": test_ids,
        "scaler": scaler,
        "p": X.shape[1],
        "feature_names": list(feature_data.columns),
    }


def split_summary(data, D, label_col="Label"):
    """Ringkasan pool training, data normal untuk AE, validasi, dan testing."""
    y = data.reset_index(drop=True)[label_col].to_numpy()
    rows = []
    for name, ids in [
        ("Pool training (60%)", D["train_pool_ids"]),
        ("Training AE (normal saja)", D["train_ids"]),
        ("Validasi (20%)", D["val_ids"]),
        ("Testing (20%)", D["test_ids"]),
    ]:
        rows.append({"Bagian": name, "Normal": int((y[ids] == 0).sum()),
                     "Anomali": int((y[ids] == 1).sum()), "Total": len(ids)})
    return pd.DataFrame(rows)


# =============================================================================
# 3. Shallow Autoencoder
# =============================================================================
class ShallowAE(nn.Module):
    """Arsitektur simetris p -> H -> Z -> H -> p; ReLU pada hidden layer,
    linear pada bottleneck dan output."""

    def __init__(self, p, H, Z):
        super().__init__()
        if not 0 < Z < min(p, H):
            raise ValueError("Bottleneck harus lebih kecil dari p dan H.")
        self.encoder = nn.Sequential(nn.Linear(p, H), nn.ReLU(), nn.Linear(H, Z))
        self.decoder = nn.Sequential(nn.Linear(Z, H), nn.ReLU(), nn.Linear(H, p))

    def forward(self, x):
        return self.decoder(self.encoder(x))


def train_ae(X_train, H=8, Z=2, eta=1e-3, epochs=20, batch_size=32, seed=SEED):
    """Melatih AE dengan Adam untuk meminimalkan MSE. Seed yang sama -> hasil yang sama."""
    torch.manual_seed(seed)
    model = ShallowAE(X_train.shape[1], int(H), int(Z))
    opt = torch.optim.Adam(model.parameters(), lr=float(eta))
    loss_fn = nn.MSELoss()
    x = torch.from_numpy(np.ascontiguousarray(X_train, dtype=np.float32))
    loader = DataLoader(TensorDataset(x), batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    history = []
    for _ in range(epochs):
        model.train()
        total = 0.0
        for (batch,) in loader:
            opt.zero_grad()
            loss = loss_fn(model(batch), batch)
            loss.backward()
            opt.step()
            total += loss.item() * len(batch)
        history.append(total / len(x))
    return model, history


def reconstruction_error(model, X):
    """e_i = (1/p) * sum_j (x_ij - xhat_ij)^2"""
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
        return ((x - model(x)) ** 2).mean(dim=1).numpy().astype(float)


# =============================================================================
# 4. Threshold dan evaluasi
# =============================================================================
def choose_threshold(y, errors):
    """Threshold yang memaksimalkan F1 pada data validasi (aturan: anomali jika e > tau).

    Kandidat = semua nilai error unik + satu nilai tepat di bawah minimum.
    Jika F1 sama, dipilih threshold terbesar (alarm lebih sedikit).
    Versi tervektorisasi: hasilnya sama dengan mencoba f1_score di setiap kandidat,
    tetapi jauh lebih cepat (penting karena dipanggil di setiap evaluasi SA/GA).
    """
    y = np.asarray(y).astype(int)
    errors = np.asarray(errors, dtype=float)
    n, n_pos = len(y), int(y.sum())
    order = np.argsort(errors, kind="mergesort")
    e_sorted, y_sorted = errors[order], y[order]
    uniq, first_idx = np.unique(e_sorted, return_index=True)
    after_last = np.r_[first_idx[1:], n]            # indeks setelah nilai unik ke-k
    pos_from = np.r_[np.cumsum(y_sorted[::-1])[::-1], 0]   # jumlah positif di posisi >= i
    tp = np.r_[n_pos, pos_from[after_last]]          # prediksi positif: e > tau
    pred_pos = np.r_[n, n - after_last]
    denom = pred_pos + n_pos
    f1 = np.divide(2.0 * tp, denom, out=np.zeros(len(tp)), where=denom > 0)
    candidates = np.r_[np.nextafter(errors.min(), -np.inf), uniq]
    best = np.flatnonzero(f1 >= f1.max() - 1e-12)[-1]
    return float(candidates[best]), float(f1[best])


def evaluate(y, errors, threshold):
    pred = (np.asarray(errors) > threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred, zero_division=0),
            "FPR": fp / (fp + tn) if (fp + tn) else 0.0,
            "F1": f1_score(y, pred, zero_division=0),
            "ROC_AUC": roc_auc_score(y, errors),
            "AP": average_precision_score(y, errors),
            "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}


# =============================================================================
# 5. Ruang pencarian dan fungsi objektif
# =============================================================================
@dataclass(frozen=True)
class SearchSpace:
    """theta = (H, Z, log10 eta). Bottleneck Z dibatasi < min(p, H)."""
    H_min: int = 4
    H_max: int = 16
    Z_min: int = 1
    Z_max: int = 4
    log_eta_min: float = -4.0
    log_eta_max: float = -1.0


SPACE = SearchSpace()
BASELINE_THETA = (8, 2, -3.0)    # (H, Z, log10 eta) = (8, 2, 0.001)


def repair(theta, p, space=SPACE):
    """Membulatkan dan memotong theta agar selalu valid."""
    H, Z, le = theta
    H = int(np.clip(round(H), space.H_min, space.H_max))
    z_hi = max(space.Z_min, min(space.Z_max, p - 1, H - 1))
    Z = int(np.clip(round(Z), space.Z_min, z_hi))
    le = float(np.round(np.clip(le, space.log_eta_min, space.log_eta_max), 3))
    return (H, Z, le)


def random_theta(rng, p, space=SPACE):
    z_hi = max(space.Z_min, min(space.Z_max, p - 1, space.H_max - 1))
    return repair((rng.integers(space.H_min, space.H_max + 1),
                   rng.integers(space.Z_min, z_hi + 1),
                   rng.uniform(space.log_eta_min, space.log_eta_max)), p, space)


def theta_str(theta):
    H, Z, le = theta
    return f"H={H}, Z={Z}, η={10 ** le:.2g}"


def objective(theta, D, epochs=20, batch_size=32, train_seed=SEED):
    """f(theta) = 1 - F1 validasi. Hanya memakai data training dan validasi."""
    H, Z, le = theta
    model, _ = train_ae(D["X_train"], H=H, Z=Z, eta=10 ** le, epochs=epochs,
                        batch_size=batch_size, seed=train_seed)
    errors = reconstruction_error(model, D["X_val"])
    tau, f1 = choose_threshold(D["y_val"], errors)
    return 1.0 - f1, tau


class BudgetExhausted(Exception):
    pass


class Evaluator:
    """Membungkus fungsi objektif: menghitung jumlah evaluasi (budget),
    menyimpan cache theta yang sudah pernah dilatih, dan mencatat riwayat konvergensi.
    Setiap pemanggilan dihitung sebagai satu evaluasi, termasuk yang diambil dari cache."""

    def __init__(self, D, budget=50, epochs=20, batch_size=32, train_seed=SEED,
                 callback=None):
        self.D, self.p = D, D["p"]
        self.budget, self.epochs, self.batch_size = budget, epochs, batch_size
        self.train_seed, self.callback = train_seed, callback
        self.cache, self.history = {}, []
        self.n_eval, self.cache_hits = 0, 0
        self.best_theta, self.best_obj, self.best_tau = None, math.inf, None

    def remaining(self):
        return self.budget - self.n_eval

    def __call__(self, theta):
        if self.n_eval >= self.budget:
            raise BudgetExhausted
        theta = repair(theta, self.p)
        if theta in self.cache:
            obj, tau = self.cache[theta]
            self.cache_hits += 1
        else:
            obj, tau = objective(theta, self.D, self.epochs, self.batch_size, self.train_seed)
            self.cache[theta] = (obj, tau)
        self.n_eval += 1
        if obj < self.best_obj:
            self.best_theta, self.best_obj, self.best_tau = theta, obj, tau
        self.history.append({"evaluasi": self.n_eval, "H": theta[0], "Z": theta[1],
                             "eta": 10 ** theta[2], "objektif": obj,
                             "terbaik": self.best_obj})
        if self.callback is not None:
            self.callback(self)
        return obj


# =============================================================================
# 6. Simulated Annealing dan Genetic Algorithm
# =============================================================================
def _move_gene(theta, j, rng, step_eta):
    H, Z, le = theta
    if j == 0:
        H += rng.choice([-2, -1, 1, 2])
    elif j == 1:
        Z += rng.choice([-1, 1])
    else:
        le += rng.normal(0.0, step_eta)
    return (H, Z, le)


def neighbor(theta, rng, p, step_eta=0.3, tries=20):
    """Tetangga: ubah satu hyperparameter secara acak (H +-1/2, Z +-1, log eta + N(0, step))."""
    for _ in range(tries):
        cand = repair(_move_gene(theta, rng.integers(3), rng, step_eta), p)
        if cand != theta:
            return cand
    return cand


def simulated_annealing(ev, T0=0.05, alpha=0.90, step_eta=0.3, seed=SEED, x0=None):
    """SA dengan pendinginan geometrik T <- alpha*T setelah setiap evaluasi.
    Solusi lebih buruk diterima dengan peluang exp(-Delta/T).
    x0: solusi awal (None = acak)."""
    rng = np.random.default_rng(seed)
    x = repair(x0, ev.p) if x0 is not None else random_theta(rng, ev.p)
    fx = ev(x)
    T, accepted, worse_accepted, steps = T0, 0, 0, 0
    temps = [T]
    while ev.remaining() > 0:
        y = neighbor(x, rng, ev.p, step_eta)
        fy = ev(y)
        d = fy - fx
        steps += 1
        if d <= 0 or rng.random() < math.exp(-d / T):
            accepted += 1
            worse_accepted += d > 0
            x, fx = y, fy
        T = max(T * alpha, 1e-12)
        temps.append(T)
    return {"accept_rate": accepted / max(steps, 1),
            "worse_accepted": int(worse_accepted), "T_akhir": T,
            "suhu": temps}


def _tournament(pop, fit, rng, k):
    idx = rng.choice(len(pop), size=min(k, len(pop)), replace=False)
    return pop[min(idx, key=lambda i: fit[i])]


def _crossover(a, b, rng):
    """Uniform crossover untuk H dan Z, blend crossover untuk log eta."""
    w = rng.random()
    return (a[0] if rng.random() < 0.5 else b[0],
            a[1] if rng.random() < 0.5 else b[1],
            w * a[2] + (1 - w) * b[2])


def _mutate(theta, rng, pm, step_eta):
    for j in range(3):
        if rng.random() < pm:
            theta = _move_gene(theta, j, rng, step_eta)
    return theta


def genetic_algorithm(ev, pop_size=10, pc=0.8, pm=0.2, tour_k=3, elite=1,
                      step_eta=0.3, seed=SEED, x0=None):
    """GA generasional: seleksi turnamen, crossover, mutasi, dan elitisme.
    Berhenti ketika budget evaluasi habis (generasi terakhir boleh tidak penuh).
    x0: satu individu populasi awal (None = semua acak)."""
    if ev.budget < pop_size:
        raise ValueError("Budget evaluasi harus >= ukuran populasi.")
    rng = np.random.default_rng(seed)
    pop = [random_theta(rng, ev.p) for _ in range(pop_size)]
    if x0 is not None:
        pop[0] = repair(x0, ev.p)
    fit = [ev(x) for x in pop]
    generations = 0
    while ev.remaining() > 0:
        order = np.argsort(fit, kind="stable")
        new_pop = [pop[i] for i in order[:elite]]
        new_fit = [fit[i] for i in order[:elite]]
        while len(new_pop) < pop_size and ev.remaining() > 0:
            p1 = _tournament(pop, fit, rng, tour_k)
            p2 = _tournament(pop, fit, rng, tour_k)
            child = _crossover(p1, p2, rng) if rng.random() < pc else p1
            child = repair(_mutate(child, rng, pm, step_eta), ev.p)
            new_pop.append(child)
            new_fit.append(ev(child))
        pop, fit = new_pop, new_fit
        generations += 1
    return {"generasi": generations}


def run_search(method, D, budget=50, epochs=20, batch_size=32, seed=SEED,
               train_seed=SEED, callback=None, sa_params=None, ga_params=None,
               warm_start=True):
    """Menjalankan SA atau GA dan mengembalikan theta terbaik, riwayat, dan waktu.
    warm_start=True: SA mulai dari theta AE standar dan GA memasukkannya ke populasi
    awal, sehingga objektif validasi hasil tuning tidak pernah lebih buruk dari baseline."""
    ev = Evaluator(D, budget, epochs, batch_size, train_seed, callback)
    x0 = BASELINE_THETA if warm_start else None
    start = time.perf_counter()
    if method == "SA":
        info = simulated_annealing(ev, seed=seed, x0=x0, **(sa_params or {}))
    elif method == "GA":
        info = genetic_algorithm(ev, seed=seed, x0=x0, **(ga_params or {}))
    else:
        raise ValueError("method harus 'SA' atau 'GA'.")
    return {"method": method, "best_theta": ev.best_theta, "best_obj": ev.best_obj,
            "best_tau": ev.best_tau, "n_eval": ev.n_eval, "cache_hits": ev.cache_hits,
            "history": pd.DataFrame(ev.history), "time_s": time.perf_counter() - start,
            "info": info}


# =============================================================================
# 7. Model akhir dan perbandingan metode
# =============================================================================
def fit_and_evaluate(theta, D, epochs=20, batch_size=32, train_seed=SEED):
    """Melatih ulang AE dengan theta terpilih, menetapkan threshold di validasi,
    lalu menilai data testing (testing tidak pernah dipakai saat pencarian)."""
    H, Z, le = theta
    start = time.perf_counter()
    model, loss = train_ae(D["X_train"], H=H, Z=Z, eta=10 ** le, epochs=epochs,
                           batch_size=batch_size, seed=train_seed)
    train_s = time.perf_counter() - start
    val_err = reconstruction_error(model, D["X_val"])
    tau, f1_val = choose_threshold(D["y_val"], val_err)
    test_err = reconstruction_error(model, D["X_test"])
    return {"theta": theta, "model": model, "loss": loss, "tau": tau, "F1_val": f1_val,
            "val_errors": val_err, "test_errors": test_err, "train_s": train_s,
            "metrics": evaluate(D["y_test"], test_err, tau)}


def build_results(D, searches, epochs=20, batch_size=32, train_seed=SEED):
    """Menyusun hasil akhir: AE standar (theta awal, tanpa tuning) dan model
    hasil pencarian (mis. {"AE-SA": hasil_SA, "AE-GA": hasil_GA})."""
    results = {}
    base = fit_and_evaluate(BASELINE_THETA, D, epochs, batch_size, train_seed)
    base.update(search=None, time_opt=0.0, time_s=base["train_s"], n_eval=1)
    results["AE standar"] = base
    for name, search in searches.items():
        final = fit_and_evaluate(search["best_theta"], D, epochs, batch_size, train_seed)
        final.update(search=search, time_opt=search["time_s"],
                     time_s=search["time_s"] + final["train_s"], n_eval=search["n_eval"])
        results[name] = final
    return results


def compare_methods(D, budget=50, epochs=20, batch_size=32, seed=SEED, train_seed=SEED,
                    sa_params=None, ga_params=None, callback=None, warm_start=True):
    """AE standar vs AE-SA vs AE-GA dengan budget evaluasi yang sama."""
    searches = {}
    for name, method in [("AE-SA", "SA"), ("AE-GA", "GA")]:
        cb = (lambda ev, m=method: callback(m, ev)) if callback else None
        searches[name] = run_search(method, D, budget, epochs, batch_size, seed,
                                    train_seed, cb, sa_params, ga_params, warm_start)
    return build_results(D, searches, epochs, batch_size, train_seed)


def summary_table(results):
    rows = []
    for name, r in results.items():
        H, Z, le = r["theta"]
        row = {"Metode": name, "H": H, "Z": Z, "eta": 10 ** le,
               "Evaluasi": r["n_eval"], "Objektif_val": 1 - r["F1_val"],
               "Threshold": r["tau"], "Waktu_optimasi_s": r["time_opt"],
               "Waktu_training_akhir_s": r["train_s"], "Waktu_total_s": r["time_s"]}
        row.update({k: v for k, v in r["metrics"].items()
                    if k in ("Precision", "Recall", "FPR", "F1", "ROC_AUC", "AP")})
        rows.append(row)
    return pd.DataFrame(rows).set_index("Metode")


def anomaly_table(data, D, result, label_col="Label"):
    """Tabel observasi testing beserta error, threshold, dan prediksi (urut error terbesar)."""
    out = data.reset_index(drop=True).loc[D["test_ids"]].copy()
    out.insert(0, "ID_observasi", D["test_ids"] + 1)
    out["Reconstruction_Error"] = result["test_errors"]
    out["Threshold"] = result["tau"]
    out["Prediksi"] = (result["test_errors"] > result["tau"]).astype(int)
    return out.sort_values("Reconstruction_Error", ascending=False)


# =============================================================================
# 8. Analisis sensitivitas dan Monte Carlo
# =============================================================================
def repeat_on_dataset(D, seeds=(1, 2, 3), budget=50, epochs=20, batch_size=32,
                      sa_params=None, ga_params=None, warm_start=True, verbose=True):
    """Menjalankan AE standar, AE-SA, AE-GA pada satu dataset dengan beberapa seed algoritma
    (pembagian data tetap). Mengembalikan tabel per seed dan hasil seed terakhir."""
    rows, last = [], None
    for s in seeds:
        t0 = time.perf_counter()
        res = compare_methods(D, budget, epochs, batch_size, seed=SEED + s,
                              sa_params=sa_params, ga_params=ga_params,
                              warm_start=warm_start)
        for m, r in res.items():
            H, Z, le = r["theta"]
            row = {"Seed": s, "Metode": m, "H": H, "Z": Z, "eta": 10 ** le,
                   "Evaluasi": r["n_eval"], "Objektif_val": 1 - r["F1_val"],
                   "Waktu_s": r["time_s"]}
            row.update(r["metrics"])
            rows.append(row)
        if verbose:
            f1 = {m: round(r["metrics"]["F1"], 3) for m, r in res.items()}
            print(f"Seed {s}: F1 test {f1} ({time.perf_counter() - t0:.1f} s)")
        last = res
    return pd.DataFrame(rows), last


def estimate_runtime(D, epochs=20, batch_size=32, n_trials=3):
    """Rata-rata waktu (detik) untuk satu kali evaluasi fungsi objektif."""
    times = []
    for _ in range(n_trials):
        t = time.perf_counter()
        objective(BASELINE_THETA, D, epochs, batch_size)
        times.append(time.perf_counter() - t)
    return float(np.mean(times))


def sensitivity_analysis(D, method, param, values, seeds=(1, 2, 3), budget=50,
                         epochs=20, batch_size=32, base_params=None, warm_start=True,
                         callback=None):
    """Mengubah satu parameter algoritma (mis. alpha pada SA, pm pada GA),
    parameter lain tetap. Diulang untuk beberapa seed algoritma."""
    rows = []
    for v in values:
        params = dict(base_params or {})
        params[param] = v
        for s in seeds:
            kw = {"sa_params": params} if method == "SA" else {"ga_params": params}
            if callback is not None:
                callback(len(rows), len(values) * len(seeds), f"{method} {param}={v}, seed {s}")
            r = run_search(method, D, budget, epochs, batch_size, seed=SEED + s,
                           warm_start=warm_start, **kw)
            final = fit_and_evaluate(r["best_theta"], D, epochs, batch_size)
            rows.append({"Metode": method, "Parameter": param, "Nilai": v, "Seed": s,
                         "Objektif_val": r["best_obj"], "F1_test": final["metrics"]["F1"],
                         "ROC_AUC_test": final["metrics"]["ROC_AUC"],
                         "Waktu_s": r["time_s"], "Theta": theta_str(r["best_theta"])})
    return pd.DataFrame(rows)


def run_monte_carlo(scenarios=range(1, 10), reps=range(1, 6), budget=50, epochs=20,
                    batch_size=32, sa_params=None, ga_params=None, warm_start=True,
                    out_csv="hasil_monte_carlo.csv", verbose=True, callback=None):
    """Replikasi Monte Carlo: setiap (skenario, replikasi) memakai data dan pembagian
    yang sama untuk ketiga metode. Jika out_csv diberikan, hasil disimpan per baris
    sehingga bisa dilanjutkan (resume) bila proses terhenti; out_csv=None = di memori saja."""
    scenarios, reps = list(scenarios), list(reps)
    done, all_rows = set(), []
    if out_csv and os.path.exists(out_csv):
        old = pd.read_csv(out_csv)
        done = set(zip(old.Skenario, old.Replikasi, old.Metode))
        all_rows = old.to_dict("records")
    total = len(scenarios) * len(reps)
    k = 0
    for sid in scenarios:
        for rep in reps:
            k += 1
            if callback is not None:
                callback(k - 1, total, f"S{sid} replikasi {rep}")
            if all((sid, rep, m) in done for m in METHODS):
                continue
            t0 = time.perf_counter()
            data, _, eps, delta = generate_data(sid, rep)
            D = prepare_data(data, seed=SEED + rep)
            res = compare_methods(D, budget, epochs, batch_size,
                                  seed=SEED + 1000 * sid + rep,
                                  sa_params=sa_params, ga_params=ga_params,
                                  warm_start=warm_start)
            rows = []
            for m, r in res.items():
                if (sid, rep, m) in done:
                    continue
                H, Z, le = r["theta"]
                row = {"Skenario": sid, "Replikasi": rep, "eps": eps, "delta": delta,
                       "Metode": m, "H": H, "Z": Z, "eta": 10 ** le,
                       "Evaluasi": r["n_eval"], "Objektif_val": 1 - r["F1_val"],
                       "Waktu_s": r["time_s"]}
                row.update(r["metrics"])
                rows.append(row)
            all_rows.extend(rows)
            if out_csv:
                pd.DataFrame(rows).to_csv(out_csv, mode="a", index=False,
                                          header=not os.path.exists(out_csv))
            if verbose:
                f1 = {m: round(r["metrics"]["F1"], 3) for m, r in res.items()}
                print(f"[{k}/{total}] S{sid} rep {rep}: F1 test {f1} "
                      f"({time.perf_counter() - t0:.1f} s)")
    if callback is not None:
        callback(total, total, "selesai")
    return pd.DataFrame(all_rows)


def summarize_mc(mc, metrics=("F1", "Precision", "Recall", "ROC_AUC", "Waktu_s")):
    """Rata-rata dan simpangan baku per skenario dan metode."""
    agg = mc.groupby(["Skenario", "Metode"])[list(metrics)].agg(["mean", "std"])
    return agg.round(4)


def paired_test(mc, metric="F1", a="AE-SA", b="AE-GA"):
    """Uji peringkat bertanda Wilcoxon berpasangan (pasangan = skenario x replikasi)."""
    from scipy.stats import wilcoxon
    wide = mc.pivot_table(index=["Skenario", "Replikasi"], columns="Metode", values=metric)
    diff = (wide[a] - wide[b]).dropna()
    if (diff == 0).all():
        return {"n_pasangan": len(diff), "median_selisih": 0.0, "p_value": 1.0}
    stat = wilcoxon(wide.loc[diff.index, a], wide.loc[diff.index, b], zero_method="zsplit")
    return {"n_pasangan": len(diff), "median_selisih": float(diff.median()),
            "statistik": float(stat.statistic), "p_value": float(stat.pvalue)}
