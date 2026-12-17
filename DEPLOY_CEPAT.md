# DEPLOY — 5 langkah

1. share.streamlit.io -> app kamu -> menu "..." -> Delete app
2. Create app -> repo: cindykusumaningrum44-web/fraud-detection-api
3. Branch: main   |   Main file path: streamlit_app.py
4. Advanced settings -> Python version: 3.12   (JANGAN 3.14)
5. Deploy

Kalau build gagal: buka "Manage app" (kanan bawah) -> copy 5 baris log terakhir.

## Kenapa Python 3.12
Cloud default 3.14, tapi numpy 2.2.6 / scipy 1.15.3 / scikit-learn 1.6.1
belum punya wheel cp314 -> pip gagal build -> "installer returned a non-zero exit code".

## URL repo
https://github.com/cindykusumaningrum44-web/fraud-detection-api
