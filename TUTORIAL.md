# TUTORIAL — dari GitHub ke Streamlit (tanpa Hugging Face)

Panduan lengkap: ambil project dari GitHub, jalankan Streamlit di komputer sendiri,
lalu (opsional) publish ke internet gratis lewat Streamlit Community Cloud.

---

## 0. Ringkasan 30 detik

| Mau apa | Perintah |
|---|---|
| Jalanin di laptop | `streamlit run streamlit_app.py` → buka `http://localhost:8501` |
| Publish ke internet | push repo → share.streamlit.io → main file: `streamlit_app.py` |
| Butuh Flask? | **Tidak.** Flask cuma dipakai kalau kamu pilih mode "API Flask" |

Streamlit punya **2 mode** (radio di sidebar):

- **Direct (model lokal)** — default. Model `.joblib` di-load langsung di dalam proses
  Streamlit. Tidak perlu Flask, tidak perlu server apa pun.
- **API Flask** — Streamlit kirim HTTP ke `app.py` di port 5001. Perlu Flask hidup.

Dua-duanya pakai logika yang sama (`features/inference.py`), jadi hasil prediksi identik.

---

## 1. Peta file — mana yang dipakai, mana yang tidak

| File / folder | Fungsi | Dipakai mode Direct? |
|---|---|---|
| `streamlit_app.py` | **UI utama** — ini yang dijalankan | ✅ ya |
| `features/inference.py` | load model + prediksi + threshold + penjelasan | ✅ ya |
| `features/feature_builder.py` | ubah input user jadi 29 fitur model | ✅ ya |
| `features/explainer.py` | hitung `top_factors` (kenapa dicurigai) | ✅ ya |
| `features/categories.json` | isi dropdown (state, kategori, job, dll) | ✅ ya |
| `models/*.joblib` | model + preprocessor | ✅ ya (**wajib ada**) |
| `requirements.txt` | daftar dependency | ✅ ya |
| `app.py` | REST API Flask (`/predict`, `/health`) | ❌ tidak (hanya mode API) |
| `frontend/`, `mobile/` | frontend HTML & Capacitor (eksperimen lama) | ❌ tidak |
| `tests/`, `load_tests/` | pytest & locust | ❌ tidak |
| `main.py`, `app/`, `schemas/` | stub FastAPI lama / struktur lama | ❌ tidak |

---

## 2. BAGIAN A — Jalankan di komputer sendiri dari GitHub

### Langkah 1 — Clone repo

```bash
git clone https://github.com/<username>/<repo>.git
cd <repo>
```

### Langkah 2 — Bikin virtual environment + install

Windows (Git Bash / PowerShell):

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install --upgrade pip
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

> Versi Python yang aman: **3.10 – 3.12**. Model di-pickle pakai
> `scikit-learn==1.6.1`, jadi pin itu di `requirements.txt` **jangan diubah** —
> kalau versi sklearn beda, `joblib.load` akan error `InconsistentVersionWarning`
> atau gagal total.

### Langkah 3 — ⚠️ Taruh file model (INI YANG SERING KELEWAT)

`.gitignore` berisi:

```
models/*.joblib
models/*.json
```

Artinya **model tidak pernah ikut ke GitHub**. Setelah clone, folder `models/`
cuma berisi `anscombe.json`. Kamu harus menyalin dari folder project lama:

```
models/ensemble_model_enhanced.joblib     (97 MB)
models/preprocessor_enhanced.joblib       (48 KB)
```

Cek dulu sudah masuk:

```bash
ls -lh models/
```

Harus muncul dua file `.joblib` di atas. Kalau tidak, aplikasi akan berhenti dengan
`FileNotFoundError: Model tidak ditemukan: .../models/ensemble_model_enhanced.joblib`.

### Langkah 4 — Jalankan Streamlit

```bash
.venv/Scripts/python.exe -m streamlit run streamlit_app.py
```

Yang terjadi:

1. Terminal menampilkan `Local URL: http://localhost:8501` → buka di browser.
2. Sidebar kiri atas: mode **Direct (model lokal)** sudah terpilih.
3. Kalau muncul `✅ Model lokal siap` → semua beres.
4. Isi tab **Transaksi** (Location + Amount wajib), tab lain opsional.
5. Klik **🔍 Cek Transaksi**.

Hasil yang muncul: kartu **Fraud Probability / Decision / Latency**, badge
`ALLOW` / `REVIEW` / `BLOCK`, tabel **Faktor paling berpengaruh**, dan riwayat sesi.

### Langkah 5 — (opsional) mode API Flask

Cuma kalau kamu memang mau lewat Flask. Butuh **dua terminal**:

```bash
# terminal 1
.venv/Scripts/python.exe app.py            # http://127.0.0.1:5001

# terminal 2
.venv/Scripts/python.exe -m streamlit run streamlit_app.py
```

Lalu di sidebar Streamlit pilih **API Flask**. Kalau muncul `✅ API online`, siap.
Port Flask = **5001**, port Streamlit = **8501** — jangan ketuker.

---

## 3. BAGIAN B — Publish ke internet (Streamlit Community Cloud, gratis)

Ini pengganti Hugging Face. Gratis, langsung dari repo GitHub, tidak perlu Docker.

### Langkah 0 — Pastikan repo ini benar-benar punya remote GitHub

Cek dulu. Di mesin ini hasilnya:

```bash
$ git remote -v
hf  https://huggingface.co/spaces/<user>/fraud_detection_api (fetch)
hf  https://huggingface.co/spaces/<user>/fraud_detection_api (push)
```

**Status sekarang (sudah beres):** remote GitHub sudah aktif dan repo sudah di-push.

```bash
$ git remote -v
gh  https://github.com/cindykusumaningrum44-web/fraud-detection-api.git
hf  https://huggingface.co/spaces/cindyy287/fraud_detection_api   # sudah tidak dipakai
```

Repo-nya **public**, jadi muncul langsung di dropdown Streamlit Cloud tanpa
langkah *Grant access*.

Kalau kamu memakai mesin/clone lain yang belum punya remote GitHub, tambahkan:

Remote lama hanya **Hugging Face** (`hf`), belum ada GitHub. Kalau kasusmu
sama, tambahkan:

```bash
# kalau space HF sudah tidak dipakai:
git remote remove hf

# daftarkan GitHub sebagai origin
git remote add origin https://github.com/<username>/<repo>.git
git push -u origin main
```

Kalau HF masih mau dipakai, **jangan** `remove hf` — cukup tambahkan `origin`.

> Catatan: commit terakhir di mesin ini masih `2d5b8df Add Docker app for fraud detection API`,
> jadi `streamlit_app.py` dan `features/*` baru **belum pernah ke-push**. Itu sebabnya
> langkah commit di bawah wajib.

### Langkah 1 — Kecilkan model dulu (penting!)

GitHub menolak file > 100 MB dan tidak nyaman untuk file > 50 MB. Model kamu 97 MB.
Kecilkan **tanpa mengubah kode sama sekali** — `joblib` bisa compress dan tetap
di-load dengan `joblib.load` biasa:

```bash
.venv/Scripts/python.exe -c "import joblib,os; p='models/ensemble_model_enhanced.joblib'; m=joblib.load(p); joblib.dump(m,p,compress=3); print('jadi', round(os.path.getsize(p)/1e6,1),'MB')"
```

Hasil terukur di mesin kamu: **97 MB → 19.2 MB**, dan tetap bisa di-load (sudah dites).
Lakukan hal yang sama untuk preprocessor (48 KB, tidak wajib).

### Langkah 2 — Izinkan model masuk repo

Edit `.gitignore`, hapus atau comment dua baris ini:

```
# models/*.joblib
# models/*.json
```

Lalu cek ukuran total sebelum push (idealnya < 100 MB):

```bash
du -sh models/
```

> Kalau tidak mau model masuk git, alternatifnya: upload ke Google Drive /
> GitHub Releases, lalu tambahkan kode download di awal `streamlit_app.py`.
> Lebih ribet — untuk project ini, compress + commit adalah cara paling simpel.

### Langkah 3 — Commit & push

```bash
git add .
git commit -m "Streamlit direct mode + input lengkap + explainer"
git push
```

Pastikan file-file ini **ikut** ter-push (cek di halaman repo GitHub):

- `streamlit_app.py`
- `features/categories.json`, `features/inference.py`, `features/explainer.py`
- `features/feature_builder.py`
- `models/ensemble_model_enhanced.joblib`, `models/preprocessor_enhanced.joblib`
- `requirements.txt`

### Langkah 4 — Deploy

1. Buka <https://share.streamlit.io> → login pakai akun GitHub.
2. **Create app** → **Deploy a public app from GitHub**.
3. Isi:
   - **Repository**: `<username>/<repo>`
   - **Branch**: `main`
   - **Main file path**: `streamlit_app.py`  ← **bukan** `app.py`
4. (Opsional) **Advanced settings** → Python version `3.11` atau `3.12`.
5. **Deploy**. Build pertama 3–10 menit (install sklearn dkk).

Selesai — kamu dapat URL permanen seperti
`https://<nama-app>.streamlit.app` yang bisa dibuka siapa saja.

### Langkah 5 — Update di kemudian hari

```bash
git add .
git commit -m "update"
git push
```

Streamlit Cloud otomatis re-deploy. Kalau gagal, buka **Manage app → Logs**.

---

## 4. Troubleshooting

| Gejala | Penyebab | Solusi |
|---|---|---|
| `FileNotFoundError: Model tidak ditemukan` | `models/*.joblib` tidak ada (kena `.gitignore`) | copy manual (lokal) atau commit model (cloud) |
| `ModuleNotFoundError: streamlit` | pakai Python global, bukan venv | `.venv/Scripts/python.exe -m streamlit run streamlit_app.py` |
| `InconsistentVersionWarning` / gagal unpickle | sklearn bukan 1.6.1 | `pip install scikit-learn==1.6.1` |
| `ModuleNotFoundError: imblearn` | dependency model kurang | `pip install imbalanced-learn` |
| Sidebar: `API tidak terjangkau` | mode API dipilih tapi Flask mati | jalankan `app.py`, atau ganti ke mode **Direct** |
| `HTTP 429: Too many requests` | rate limit Flask 30 req/menit per IP | tunggu 1 menit, atau pakai mode Direct |
| `HTTP 422: Invalid request schema` | payload lama `{"features":[...]}` | payload benar: `{"location":1,"amount":250}` |
| Port 8501 sudah dipakai | Streamlit lama masih hidup | `--server.port 8502` |
| Deploy cloud: `No module named 'sklearn'` | `requirements.txt` tidak ikut / salah lokasi | pastikan di root repo |
| Deploy cloud: file > 100 MB ditolak | model belum dikompres | langkah B.1 (compress=3) |

---

## 5. FAQ — "Flask-nya dihapus saja?"

**Jangan dihapus.** Alasannya:

- Mode **API Flask** di Streamlit masih memakai `app.py`. Hapus = fitur itu mati.
- `tests/`, `load_tests/locustfile.py`, `dockerfile`, dan `READ.ME` semuanya mengacu
  ke `app.py`. Hapus = test & docker gagal.
- Untuk deploy Streamlit Cloud, `app.py` **tidak mengganggu** — hanya tidak dijalankan.

Kalau tujuanmu cuma "biar repo bersih", yang lebih aman: biarkan `app.py` apa adanya
dan cukup pakai mode **Direct**. Kalau benar-benar mau dihapus, pindahkan dulu
`tests/test_integration.py`, `load_tests/`, dan `dockerfile`.

Yang **boleh** diabaikan (tidak dipakai siapa pun): `main.py` (stub FastAPI),
folder `app/`, `frontend/`, `mobile/`, file log `server_*.log`.

---

## 6. Checklist singkat

**Lokal:**
- [ ] `git clone` + `cd`
- [ ] `python -m venv .venv` + `pip install -r requirements.txt`
- [ ] copy `models/*.joblib` dari folder lama
- [ ] `streamlit run streamlit_app.py` → `localhost:8501`
- [ ] sidebar hijau: **Model lokal siap**

**Cloud:**
- [ ] compress model (`compress=3`) → ~19 MB
- [ ] buang `models/*.joblib` dari `.gitignore`
- [ ] `git add . && git commit && git push`
- [ ] share.streamlit.io → main file **`streamlit_app.py`** → Deploy
- [ ] tes prediksi di URL publik

---

## PENTING — Python version di Streamlit Cloud

Streamlit Cloud sekarang default ke **Python 3.14**. Lib yang dipin di
`requirements.txt` (numpy 2.2.6, scipy 1.15.3, scikit-learn 1.6.1) **tidak punya
wheel cp314**, jadi pip mencoba build dari source dan gagal dengan:

```
installer returned a non-zero exit code
Error during processing dependencies! Please fix the error and push an update...
```

**Solusi:** di dialog Deploy → **Advanced settings** → **Python version: 3.12**.
Versi Python tidak bisa diubah pada app yang sudah jalan — harus delete lalu
redeploy (subdomain bisa dipakai ulang).

Kenapa 3.12 dan bukan 3.14: `runtime.txt` **diabaikan** oleh Community Cloud,
jadi satu-satunya cara adalah dropdown Advanced settings itu.

Kalau suatu saat mau 3.14, semua lib harus naik ke versi ber-wheel cp314 dan
model perlu di-retrain/re-save dengan scikit-learn versi baru.
