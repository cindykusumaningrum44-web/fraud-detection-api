PWA Quick Start

1. Files added:
   - `manifest.json` (app metadata)
   - `sw.js` (service worker, simple cache-first strategy)
   - `icons/icon.svg` (app icon)

2. How to test locally:
   - Serve the `frontend` folder on a local web server (HTTP is fine for dev):
     ```powershell
     cd frontend
     python -m http.server 8000
     ```
   - Open http://localhost:8000/fraud_detection_frontend.html in Chrome on desktop or mobile (or use device on same network).
   - To test installable behavior on mobile, use `ngrok http 8000` and open the forwarded HTTPS URL in mobile Chrome.

3. Notes:
   - For production installable PWA, serve via HTTPS.
   - Improve `sw.js` for asset versioning and more sophisticated caching strategies as needed.
