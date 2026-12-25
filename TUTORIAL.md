 # Deploy — 5 steps

   1. share.streamlit.io -> pick the app -> "..." menu -> Delete app
   2. Create app -> repo: cindykusumaningrum44-web/fraud-detection-api
   3. Branch: main   |   Main file path: streamlit_app.py
   4. Advanced settings -> Python version: 3.12   (do NOT pick 3.14)
   5. Deploy

   If the build fails: open "Manage app" (bottom right) -> copy the
 last 5 log lines.

   ## Why 3.12

   Cloud defaults to 3.14, but numpy 2.2.6 / scipy 1.15.3 /
 scikit-learn 1.6.1
   have no cp314 wheel yet. pip falls back to building from source and
 dies with:

       installer returned a non-zero exit code

   The Python version cannot be changed on a running app, so you have
 to delete it
   and deploy again (the subdomain can be reused).

   ## Repo

   https://github.com/cindykusumaningrum44-web/fraud-detection-api
