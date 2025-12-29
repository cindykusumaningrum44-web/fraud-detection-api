Capacitor Quick Start (wrap web app into native Android/iOS)

Prereqs:
- Node.js + npm
- Android Studio (Android SDK) for Android builds
- Xcode for iOS builds (macOS only)

Steps:
1. Initialize project
```bash
mkdir mobile && cd mobile
npm init -y
npm install @capacitor/core @capacitor/cli
npx cap init fraud-detection com.example.frauddetection
```
2. Copy your web (frontend) assets
- Option A (local dev): use `npx cap copy` after you put static assets into `mobile/www/`
- Option B (hosted backend and frontend): configure Capacitor to load a remote URL (not recommended for app store)

3. Add platform
```bash
npx cap add android
# open IDE
npx cap open android
```
4. Debugging & testing
- Use `ngrok` to expose your local backend if testing on a real device and backend is on localhost:
```bash
ngrok http 5000
```
- Update API_BASE_URL in `fraud_detection_frontend.html` to the ngrok HTTPS URL during dev

Notes:
- For iOS builds you need a macOS machine with Xcode and code signing.
- Remember to configure CORS or use native HTTP plugin if you have problems with CORS.
- For better native integration later, consider adding plugin support (camera, push notifications) via Capacitor plugins.

Quick scaffold (Windows helper)

I added a PowerShell helper `mobile/setup_capacitor.ps1` that automates the basic flow on Windows:

1. Installs npm deps (creates `node_modules`)
2. Copies `frontend/` static files into `mobile/www/`
3. Runs `npx cap init` and `npx cap add android`

Run it from PowerShell (repository root):
```powershell
cd mobile
./setup_capacitor.ps1
```

Notes:
- The script will create `node_modules` and platform folders (large). Consider running it on a feature branch.
- After scaffold, run `npm run copy` then `npm run open-android` to open the Android project in Android Studio.
