# AnomalyAI Dashboard

Dashboard Streamlit untuk Final Project Komputasi Statistika Intensif (Topik B):
deteksi anomali multivariat dengan **Shallow Autoencoder** yang hyperparameter-nya
dioptimasi dengan **Simulated Annealing (SA)** dan **Genetic Algorithm (GA)**.

## Isi folder

| File | Fungsi |
|---|---|
| `app.py` | Dashboard Streamlit (file utama yang dijalankan) |
| `anomalyai_core.py` | Semua fungsi: data, autoencoder, SA, GA, evaluasi, Monte Carlo |
| `requirements.txt` | Daftar paket Python (PyTorch versi CPU) |
| `data/ai4i2020.csv` | AI4I 2020 Predictive Maintenance Dataset (UCI) |
| `.streamlit/config.toml` | Pengaturan tampilan dan batas unggah file |

## Isi dashboard

1. **Tentang**: alur project dan ruang pencarian hyperparameter.
2. **Data**: ringkasan data, pembagian stratified 60/20/20, cek standardisasi, scatter plot.
3. **Optimasi**: kurva konvergensi SA dan GA, hyperparameter terbaik, suhu SA.
4. **Evaluasi**: Precision, Recall, F1, FPR, ROC-AUC, AP, waktu, confusion matrix.
5. **Deteksi anomali**: distribusi error dan threshold, peta TP/FP/FN/TN, tabel kandidat anomali.
6. **Analisis lanjutan**: sensitivitas α (SA) dan p_m (GA), Monte Carlo 9 skenario, uji Wilcoxon.
7. **Kesimpulan**: ringkasan otomatis dari hasil yang sedang ditampilkan.

Semua tabel bisa diunduh sebagai CSV.

## Menjalankan di komputer sendiri

```bash
pip install -r requirements.txt
streamlit run app.py
```

Browser akan terbuka di `http://localhost:8501`.

## Deploy ke Streamlit Community Cloud (gratis)

1. Buat akun GitHub (jika belum), lalu buat repository baru, misalnya `anomalyai-dashboard`
   (pilih **Public**).
2. Unggah seluruh isi folder ini ke repository tersebut, **termasuk** folder `data/` dan
   `.streamlit/`. Cara termudah: di halaman repository klik **Add file → Upload files**, lalu
   seret semua file dan folder. Pastikan `app.py` berada di tingkat paling atas repository.
3. Buka https://share.streamlit.io dan masuk dengan akun GitHub.
4. Klik **Create app** (atau **New app**) → pilih repository, branch `main`, dan
   main file path `app.py`.
5. Buka **Advanced settings** dan pilih **Python 3.12**. Versi Python hanya bisa dipilih di
   sini, bukan lewat file `runtime.txt`.
6. Klik **Deploy**. Instalasi pertama (terutama PyTorch) memakan beberapa menit. Setelah
   selesai, aplikasi mendapat alamat `https://<nama-app>.streamlit.app` yang bisa dibagikan.

**Jika deploy gagal:** buka **Manage app → logs** di pojok kanan bawah halaman aplikasi.
Penyebab yang paling umum adalah versi Python; ubah ke 3.12 atau 3.11 di **Settings →
General**, lalu **Reboot app**.

## Catatan pemakaian

* **Waktu komputasi.** Data simulasi: satu analisis dengan budget 20 selesai dalam hitungan
  detik. AI4I 2020 (10.000 baris): sekitar 1 menit atau lebih, bergantung pada server.
  Server gratis memakai CPU terbatas, jadi Monte Carlo besar sebaiknya dijalankan di
  notebook/Colab.
* **Aplikasi tidur.** Aplikasi gratis akan tidur jika lama tidak dibuka; saat dibuka lagi,
  klik tombol untuk membangunkannya dan tunggu sebentar.
* **Keacakan.** SA dan GA bersifat acak. Untuk kesimpulan, gunakan Monte Carlo (rata-rata,
  simpangan baku, uji Wilcoxon), bukan satu run.
* **Data testing** tidak pernah dipakai saat pencarian; hyperparameter dan threshold dipilih
  pada data validasi.

## Sumber data

Matzka, S. (2020). AI4I 2020 Predictive Maintenance Dataset. UCI Machine Learning Repository.
https://archive.ics.uci.edu/dataset/601. Dataset ini bersifat sintetis (meniru data perawatan
prediktif industri). Jika `data/ai4i2020.csv` tidak ada, dashboard mengunduhnya otomatis dari UCI.
