# PowerShell helper: run from repository root
# Usage: Open PowerShell as Admin and run from repo root:
#   cd c:\Users\CINDY\OneDrive\Desktop\fraud_detection_api\mobile
#   ./setup_capacitor.ps1

Write-Host "1) Installing npm deps (this will create node_modules)"
npm install

Write-Host "2) Prepare www folder by copying frontend static files"
if (-Not (Test-Path -Path "./www")) { New-Item -ItemType Directory -Path ./www }
# Copy frontend files into mobile/www (overwrite)
Copy-Item -Path "..\frontend\*" -Destination "./www" -Recurse -Force

Write-Host "3) Initialize Capacitor (uses package.json script)
npm run init-capacitor

Write-Host "4) Add Android platform"
npm run add-android

Write-Host "After this you can run:\n  npm run copy\n  npm run open-android\n"
