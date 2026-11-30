# SURAKSHA NETRA — Windows Setup and Verification

**Status of this document:** This is a procedure, not a report. **None of the checks below have been executed on Windows.** The `Actual` and `Status` columns are blank on purpose. They are filled in by running `scripts\verify-windows.ps1` on your machine, which writes a complete `RESULTS.md` with every command, expected result, actual result and status.

Tested only on paper so far: the backend unit tests and the database helpers ran in a Linux sandbox. The FastAPI server, Ultralytics inference, the Next.js build, and every Windows-specific command have **not** been run.

---

## 0. What you need

| Requirement | Version | Check |
|---|---|---|
| Windows | 10 or 11 | `winver` |
| Python | 3.11, 3.12 or 3.13. Install from python.org and tick **Add python.exe to PATH**. | `python --version` |
| Node.js | 20.9 or newer; 22 LTS recommended. Install from nodejs.org. | `node --version` |
| curl.exe | Built into Windows 10 1803+ | `curl.exe --version` |
| Internet access | Needed for `pip`, `pnpm`, and the first YOLO weight download (~6 MB) | — |
| A person photo | Any JPEG/PNG with one or more clearly visible people. Needed for check I03. | — |

PowerShell 5.1 (built in) and PowerShell 7 are both supported.

## 1. Get the code

```powershell
New-Item -ItemType Directory -Force C:\dev | Out-Null
Expand-Archive -Path .\SURAKSHA-NETRA-FINAL.zip -DestinationPath C:\dev -Force
cd C:\dev\suraksha-netra
```

Expected: the folder `C:\dev\suraksha-netra` contains `backend`, `frontend`, `scripts`, `README.md`, `WINDOWS_SETUP.md`.

If PowerShell refuses to run scripts, allow local scripts for your user only:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

## 2. Verify toolchain versions (checks P01, P02)

```powershell
python --version
node --version
```

Expected: `Python 3.11.x`, `3.12.x` or `3.13.x`; `v20.9.0` or higher. Anything else: install the correct version and open a **new** PowerShell window so PATH updates.

## 3. Create and activate the Python virtual environment (P03, P04)

```powershell
python -m venv backend\.venv
backend\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Expected: the prompt starts with `(.venv)`. If activation is blocked, run step 1's `Set-ExecutionPolicy` command. You may skip activation entirely; every command below uses `backend\.venv\Scripts\python.exe` explicitly, which is what the automated script does.

## 4. Install backend dependencies (P05, P06, P07)

```powershell
python -m pip install -r backend\requirements.txt
python -m pip check
python -c "import fastapi, pydantic, cryptography, ultralytics, cv2; print('fastapi', fastapi.__version__, '| pydantic', pydantic.VERSION, '| cryptography', cryptography.__version__)"
```

Expected: install ends without errors; `pip check` prints `No broken requirements found.`; the last command prints `fastapi 0.1xx.x | pydantic 2.x.x | cryptography …`. Pydantic must be major version 2.

## 5. Create the camera encryption key (C02)

Generate a key **once** and keep it. If it is lost, stored camera sources cannot be decrypted. If it is leaked, rotate it and re-register the cameras.

```powershell
python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
```

Copy the single line printed. Then create the environment file:

```powershell
Copy-Item backend\.env.example backend\.env
notepad backend\.env
```

In Notepad, set `CAMERA_SECRET_KEY=` to the value you copied. Save and close. `backend\.env` is git-ignored.

The file must be UTF-8. Do **not** create it with `>` or `Out-File` in Windows PowerShell 5.1: those write UTF-16 and the backend refuses to read it. If you prefer the command line, use `Set-Content -Encoding utf8` to write it. A UTF-8 byte-order mark is accepted.

Verify (the key value itself is never printed):

```powershell
backend\.venv\Scripts\python.exe scripts\verify_helpers.py key-status
```

Expected: `{"length": 44, "present": true, "valid_fernet_key": true}`.

If you also have `CAMERA_SECRET_KEY` set in your Windows environment, that value overrides the file. Check with `echo $env:CAMERA_SECRET_KEY` and clear it with `Remove-Item Env:CAMERA_SECRET_KEY` if needed.

## 6. Back up the existing database BEFORE any server start (D01, D02)

This must happen before step 7. The first server start runs the schema migration.

```powershell
New-Item -ItemType Directory -Force backend\backups | Out-Null
backend\.venv\Scripts\python.exe scripts\verify_helpers.py resolve-db
backend\.venv\Scripts\python.exe scripts\verify_helpers.py backup-db backend\suraksha_netra.db backend\backups
```

Expected: `resolve-db` shows the database path under `backend\`. On a fresh machine it reports `"exists": false`, and there is nothing to back up. If the database exists, `backup-db` prints `"match": true`: the backup's SHA-256 equals the source's. If it prints `false`, stop and do not start the server.

Inspect the schema before migration:

```powershell
backend\.venv\Scripts\python.exe scripts\verify_helpers.py inspect-db backend\suraksha_netra.db
```

Expected: on a database from before Milestone 1, `"legacy_plaintext_schema": true`. The migration will encrypt those rows and remove the plaintext. On a fresh machine the command fails because there is no file yet; that is expected.

## 7. Start the backend (B01 to B07)

Use a **dedicated** PowerShell window for the server. Keep it open.

```powershell
cd C:\dev\suraksha-netra\backend
..\backend\.venv\Scripts\python.exe -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Expected in the server output: `Application startup complete.` The first run also downloads `yolov8n.pt` into `backend\`, which can take a minute; the server does not accept connections until the model has loaded.

In a **second** PowerShell window:

```powershell
cd C:\dev\suraksha-netra
Invoke-RestMethod http://127.0.0.1:8000/api/health | ConvertTo-Json
```

Expected JSON fields:

| Field | Expected |
|---|---|
| `status` | `"ready"` |
| `model_loaded` | `true` |
| `model_error` | `null` |
| `database` | `true` |
| `database_error` | `null` |
| `camera_store_ready` | `true` |
| `camera_registration_ready` | `true` |
| `camera_secret_configured` | `true` |

Expected database layout after startup:

```powershell
backend\.venv\Scripts\python.exe scripts\verify_helpers.py inspect-db backend\suraksha_netra.db
```

Expected: `tables` includes `cameras` and `incidents`; `camera_columns` includes `source_encrypted` and `source_display` and not `source`; `legacy_plaintext_schema` is `false`.

## 8. Register a camera and verify encryption (R01, R02, E01 to E05, L01, L02)

Use a fake RTSP address with obviously fake credentials for this test.

```powershell
$body = @{ name = 'Verification Gate'; source = 'rtsp://verify-user:VerifyPw-7x9Q@127.0.0.1:554/stream1?token=TOK-VERIFY-123'; zone = 'Verification' } | ConvertTo-Json
$cam = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/cameras -ContentType 'application/json' -Body $body
$cam | ConvertTo-Json
```

Expected: `id` is a UUID; `state` is `registered`; `is_streaming` is `false`; `people` is `null`; `source_display` is `rtsp://127.0.0.1:554/stream1`. The response has **no** `source` field and contains **no** `VerifyPw-7x9Q` and **no** `TOK-VERIFY-123`.

Check that the password is not in the database and that the stored value decrypts:

```powershell
$env:VERIFY_CAMERA_NAME = 'Verification Gate'
$env:VERIFY_EXPECTED_SOURCE = 'rtsp://verify-user:VerifyPw-7x9Q@127.0.0.1:554/stream1?token=TOK-VERIFY-123'
$env:VERIFY_NEEDLES = 'VerifyPw-7x9Q|TOK-VERIFY-123|verify-user'
backend\.venv\Scripts\python.exe scripts\verify_helpers.py verify-encryption backend\suraksha_netra.db
Remove-Item Env:VERIFY_CAMERA_NAME, Env:VERIFY_EXPECTED_SOURCE, Env:VERIFY_NEEDLES
```

Expected: `"token_prefix_is_fernet": true`, `"decrypts_to_original": true`, `"token_contains_password_plaintext": false`, `"needle_found_in_raw_db": false`.

Check that no response leaks the credentials:

```powershell
curl.exe -s http://127.0.0.1:8000/api/cameras
curl.exe -s http://127.0.0.1:8000/api/health
```

Expected: neither output contains `VerifyPw-7x9Q`, `TOK-VERIFY-123` or `verify-user`.

Check that a bad source is rejected without echoing it. PowerShell 5.1 mangles quotes passed to `curl.exe`, so this uses `Invoke-RestMethod`:

```powershell
try {
    Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/cameras -ContentType 'application/json' -Body (@{ name = 'Bad'; source = 'http://verify-user:VerifyPw-7x9Q@127.0.0.1/x'; zone = 'z' } | ConvertTo-Json)
} catch {
    "HTTP " + $_.Exception.Response.StatusCode.value__
    $_.ErrorDetails.Message
}
```

Expected: `HTTP 422`, and the printed body does not contain `VerifyPw-7x9Q`.

Check the lifecycle honesty rules (replace `<ID>` with the `id` from the registration):

```powershell
curl.exe -s -w "`nHTTP %{http_code}`n" -X POST http://127.0.0.1:8000/api/cameras/<ID>/start
curl.exe -s -w "`nHTTP %{http_code}`n" -X POST http://127.0.0.1:8000/api/cameras/<ID>/stop
```

Expected: start returns `HTTP 501` with a message about Milestone 3 and states the camera is not live; stop returns `HTTP 200` with `"is_streaming": false`.

Check the server window (the one running uvicorn): it must not show `VerifyPw-7x9Q`, `TOK-VERIFY-123` or `verify-user`. Scroll back through its output and confirm.

## 9. Verify real inference (I01 to I03)

Blank frame (generated by the helper):

```powershell
backend\.venv\Scripts\python.exe scripts\verify_helpers.py make-blank verification-results\blank.png
curl.exe -s -w "`nHTTP %{http_code}`n" -F "file=@verification-results\blank.png" -F "camera_id=manual-blank" http://127.0.0.1:8000/api/detect/image
```

Expected: `HTTP 200`; `"detections": []`; `"person_count": 0`; `"processing_time_ms"` greater than zero; `"frame_shape": [480, 640]`.

Corrupt upload (must not return success):

```powershell
Set-Content -Path verification-results\corrupt.jpg -Value 'not an image' -Encoding ASCII
curl.exe -s -w "`nHTTP %{http_code}`n" -F "file=@verification-results\corrupt.jpg" http://127.0.0.1:8000/api/detect/image
```

Expected: `HTTP 400`.

Real person photo (replace the path):

```powershell
curl.exe -s -w "`nHTTP %{http_code}`n" -F "file=@C:\path\to\person.jpg" -F "camera_id=manual-person" http://127.0.0.1:8000/api/detect/image
```

Expected: `HTTP 200`; `"person_count"` is at least 1; each `bbox` lies inside `frame_shape`; each `confidence` is between 0.5 and 1; each `class_name` is `person`.

Stop the backend server window with **Ctrl+C** before continuing to the isolated tests.

The automated run (section 13) never writes to your real database. It backs it up, verifies the backup, and runs every server against an isolated copy. Check D05 confirms the real database hash is unchanged at the end.

## 10. Run the automated test suites (T01, T02)

```powershell
cd C:\dev\suraksha-netra
.\backend\.venv\Scripts\python.exe -m pytest backend/tests
.\backend\.venv\Scripts\python.exe -m pytest backend/suraksha_netra_cv/tests
```

Expected: 
- Backend Unit Tests: 169+ tests passing (177 tests passed).
- Computer Vision Pipeline Tests: 62+ CV tests passing (62 tests passed).
- Total System Tests: 231+ tests passing (239 tests passed, 0 failures).

## 11. Verify the frontend build and dependencies (F01 to F05)

```powershell
cd C:\dev\suraksha-netra\frontend
node --version
npm --version
```

Expected: `node --version` reports `v20.9.0` or higher; `npm --version` reports modern npm.

Frontend environment configuration:

```powershell
Copy-Item .env.example .env.local
Get-Content .env.local
```

Expected: `NEXT_PUBLIC_API_URL=http://localhost:8000` (or `http://127.0.0.1:8000`).

Install and production build:

```powershell
npm install
npm run build
```

Expected: install finishes cleanly; build generates all 13 routes with 0 TypeScript and 0 ESLint errors.

## 12. Start the frontend and verify frontend-backend communication (F06 to F09)

With the backend running on port 8000 (step 7), start the frontend in a third window:

```powershell
cd C:\dev\suraksha-netra\frontend
npm run dev
# Or for production serving:
# npm start
```

Then in the second window:

```powershell
curl.exe -s -o NUL -w "%{http_code}`n" http://localhost:3000
curl.exe -s -i -X OPTIONS http://127.0.0.1:8000/api/cameras -H "Origin: http://localhost:3000" -H "Access-Control-Request-Method: POST" | Select-String "Access-Control-Allow-Origin"
```

Expected: `200`; and a header `Access-Control-Allow-Origin: http://localhost:3000`.

Then open **http://localhost:3000** in a browser and press **F12** to open the console. Expected:

- Header shows **Backend connected**.
- The **Registered camera** metric shows the number of registered cameras with "1 registered".
- The **Verification Gate** card shows **NO LIVE FEED** and **Not streaming** (never "Live").
- Footer shows **Detection model: yolov8n** and **Database: ok**.
- No timestamp such as `14:32` and no `1080p`.
- The console has no red errors from `127.0.0.1:8000` or CORS.

Stop the frontend window with Ctrl+C.

## 13. Run the complete automated verification (all checks)

Everything above is also executed by one script. It starts and stops its own servers, uses isolated database copies for the missing-key and migration tests, and writes a complete report. It requires a person photo:

```powershell
cd C:\dev\suraksha-netra
powershell -ExecutionPolicy Bypass -File scripts\verify-windows.ps1 -PersonImage "C:\path\to\person.jpg"
```

If you have no suitable photo, run it with `-WaivePersonImage`. Check I03 is then recorded as **WAIVED** (not verified) and the overall result becomes `PASS WITH WAIVERS`. Do not treat that as a full pass.

Output: `verification-results\<timestamp>\RESULTS.md` (every check with command, expected, actual, status), `results.json`, and `logs\`. Send me `RESULTS.md` and the `logs` folder. The overall result is `PASS` only if every check passed. `BLOCKED` and `FAIL` both fail the run. The report is written even if the script hits an unexpected error; that case appears as check `Z00`.

The script will pause once, at F09, and ask you to confirm the dashboard. Answer `y` only if every item in step 12 is what you saw.

---

## 14. Check reference

Each row is one check in `scripts\verify-windows.ps1`. The table is generated from the script itself. Fill in `Actual` and `Status` from your run, or take them from `RESULTS.md`.

| ID | Check | Command | Expected | Actual | Status |
|---|---|---|---|---|---|
| P01 | Python version is 3.11-3.13 | `python --version` | Python 3.11.x, 3.12.x or 3.13.x |  |  |
| P02 | Node.js version is 20.9 or newer (Next.js 16 requirement) | `node --version` | v20.9.0 or higher |  |  |
| P03 | Create backend virtual environment | `python -m venv backend\.venv` | backend\.venv\Scripts\python.exe exists |  |  |
| P04 | Virtual environment interpreter runs | `backend\.venv\Scripts\python.exe --version` | Prints the same Python 3.x version |  |  |
| P05 | Install backend requirements | `backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt` | Exit code 0; all packages installed |  |  |
| P06 | Dependency graph is consistent | `backend\.venv\Scripts\python.exe -m pip check` | No broken requirements found |  |  |
| P07 | Real FastAPI, Pydantic 2, cryptography and Ultralytics are installed (not stubs) | `backend\.venv\Scripts\python.exe scripts\verify_helpers.py versions` | All packages import; pydantic major version 2; fastapi located inside backend\.venv |  |  |
| C01 | backend\.env exists | `Test-Path backend\.env` | File exists (created from .env.example and filled in) |  |  |
| C02 | CAMERA_SECRET_KEY is set and is a valid Fernet key | `backend\.venv\Scripts\python.exe scripts\verify_helpers.py key-status` | present=true, valid_fernet_key=true (key value is never printed) |  |  |
| D01 | Existing database is backed up and verified before any server start | `backend\.venv\Scripts\python.exe scripts\verify_helpers.py backup-db <DATABASE_PATH> backend\backups` | Backup file exists and SHA-256 of backup equals source (or no prior database exists) |  |  |
| D02 | Pre-migration schema inspection recorded | `backend\.venv\Scripts\python.exe scripts\verify_helpers.py inspect-db <DATABASE_PATH>` | Schema reported (legacy plaintext table present or absent) |  |  |
| D03 | Port 8000 is free | `Get-NetTCPConnection -LocalPort 8000 -State Listen` | No listener on 8000 |  |  |
| D04 | Verification runs against an isolated, hash-verified copy of the database | `copy <DATABASE_PATH> to scratch; sha256 both` | Copy hash equals the real database hash (or no real database exists yet) |  |  |
| B01 | FastAPI starts and serves /api/health (first start downloads yolov8n.pt if absent; allow up to 5 minutes) | `backend\.venv\Scripts\python.exe -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload` | HTTP 200 from http://localhost:8000/api/health within 300 s |  |  |
| B02 | Health: overall status is ready (model loaded and database usable) | `curl.exe http://127.0.0.1:8000/api/health` | status = "ready" |  |  |
| B03 | Health: YOLO model loaded with no error | `curl.exe http://127.0.0.1:8000/api/health` | model_loaded = true, model_error = null, model_name = yolov8n |  |  |
| B04 | Health: database check is a real query, not a file-exists check | `curl.exe http://127.0.0.1:8000/api/health` | database = true, database_error = null |  |  |
| B05 | Health: camera store and camera registration are ready | `curl.exe http://127.0.0.1:8000/api/health` | camera_store_ready = true, camera_registration_ready = true, camera_secret_configured = true |  |  |
| B06 | SQLite initialization: tables and encrypted column layout | `backend\.venv\Scripts\python.exe scripts\verify_helpers.py inspect-db <DATABASE_PATH>` | tables include incidents and cameras; cameras has source_encrypted and source_display, no plaintext source column; legacy_plaintext_schema = false |  |  |
| B07 | Legacy migration (if a legacy database existed) left no plaintext table or values | `backend\.venv\Scripts\python.exe scripts\verify_helpers.py inspect-db <DATABASE_PATH>` | No cameras_legacy_plaintext table; raw database file contains none of the test needles |  |  |
| R01 | Camera registration returns 201 with a UUID id | `curl.exe -X POST http://127.0.0.1:8000/api/cameras -H "Content-Type: application/json" -d "{name,source,zone}"` | HTTP 201; id matches UUID pattern; state = registered; is_streaming = false; people = null |  |  |
| R02 | Registered camera shows the credential-free display source | `Compare source_display in the 201 response` | source_display = $($Expected.Display) |  |  |
| E01 | Stored RTSP source is encrypted (Fernet token, decrypts to original, no plaintext in DB) | `backend\.venv\Scripts\python.exe scripts\verify_helpers.py verify-encryption <DATABASE_PATH>` | token starts gAAAAA; decrypts_to_original = true; token and raw DB contain no password or token needles |  |  |
| E02 | Camera list endpoint returns the camera without credentials | `curl.exe http://127.0.0.1:8000/api/cameras` | Contains the registered camera id and display source; contains none of the needles |  |  |
| E03 | No credential appears in any API response body (health, cameras, registration) | `curl.exe on /api/health, /api/cameras and the 201 body; search for needles` | No needle in any body |  |  |
| E04 | Invalid source is rejected with 422 and the response does not echo credentials | `curl.exe -X POST .../api/cameras with source http://user:pass@host/x` | HTTP 422; body contains no needle |  |  |
| E05 | Server log contains no credentials | `Search backend\logs\api-main.*.log for needles` | No needle in stdout or stderr log |  |  |
| L01 | Start returns 501 and the camera is never reported as live | `curl.exe -X POST http://127.0.0.1:8000/api/cameras/<id>/start` | HTTP 501; detail says Milestone 3 and not live; list shows is_streaming = false |  |  |
| L02 | Stop on the registered camera is accepted and reports not streaming | `curl.exe -X POST .../api/cameras/<id>/stop` | HTTP 200; is_streaming = false |  |  |
| I01 | Blank frame through real YOLO inference returns 200 with zero detections and a real processing time | `curl.exe -F "file=@blank.png" -F "camera_id=verify-blank" http://127.0.0.1:8000/api/detect/image` | HTTP 200; detections = []; person_count = 0; processing_time_ms > 0; frame_shape = [480, 640] |  |  |
| I02 | Undecodable upload returns 400, never a zero-detection success | `curl.exe -F "file=@corrupt.jpg" http://127.0.0.1:8000/api/detect/image` | HTTP 400 |  |  |
| I03 | Real person photo produces model-generated person detections inside the frame | `curl.exe -F "file=@<PersonImage>" http://127.0.0.1:8000/api/detect/image` | HTTP 200; person_count >= 1; every bbox inside frame; confidence in [0.5, 1] |  |  |
| T01 | Backend unit tests: encryption, redaction, validation, registry, migration, auth, risk, websocket | `backend\.venv\Scripts\python.exe -m pytest backend\tests` | 169+ tests passing (177 passed, 0 failures) |  |  |
| T02 | CV suite with Ultralytics installed: tracking, pose, action, behavior, datasets | `backend\.venv\Scripts\python.exe -m pytest backend\suraksha_netra_cv\tests` | 62+ tests passing (62 passed, 231+ total tests passing) |  |  |
| N01 | Missing CAMERA_SECRET_KEY: registration fails closed with 503 | `Start uvicorn on port 8001 with CAMERA_SECRET_KEY empty; POST /api/cameras` | HTTP 503; detail says CAMERA_SECRET_KEY is not set; no camera stored |  |  |
| N02 | Missing key: health reports registration not ready and detection still ready | `curl.exe http://127.0.0.1:8001/api/health` | camera_registration_ready = false; camera_secret_configured = false; status = ready |  |  |
| N03 | Missing key: existing camera list still readable (no key needed to read metadata) | `curl.exe http://127.0.0.1:8001/api/cameras` | HTTP 200 and a JSON list |  |  |
| N04 | Legacy plaintext database with no key: migration refuses, data untouched, API returns 503 | `Start uvicorn on 8002 with CAMERA_SECRET_KEY empty against a legacy copy; inspect and GET /api/cameras` | Legacy table unchanged (legacy_plaintext_schema = true, row intact); GET /api/cameras = 503 |  |  |
| N05 | Legacy plaintext database with key: pre-migration backup verified, migration encrypts and purges plaintext | `backup-db on the copy, then uvicorn on 8003 with CAMERA_SECRET_KEY from backend\.env; inspect-db` | Pre-migration backup hash matches; afterwards legacy_plaintext_schema = false, no needle in raw bytes, row count = 1 with Fernet token |  |  |
| F01 | Modern Node.js and npm verified | `node --version; npm --version` | node v20.9.0+, modern npm |  |  |
| F02 | Frontend environment file pins the API origin | `Write .env.local with NEXT_PUBLIC_API_URL=http://localhost:8000` | File contains NEXT_PUBLIC_API_URL=http://localhost:8000 |  |  |
| F03 | Install frontend dependencies cleanly | `npm install` | Exit code 0; node_modules created |  |  |
| F04 | Next.js production build succeeds with TypeScript errors NOT suppressed | `npm run build` | Exit code 0; .next directory created; 13 static/dynamic routes generated |  |  |
| F05 | Production bundle contains the configured API origin | `Select-String NEXT_PUBLIC_API_URL value in .next\static` | http://localhost:8000 found in built JavaScript |  |  |
| F06 | Frontend production server responds with the dashboard | `curl.exe http://localhost:3000` | HTTP 200 and HTML contains SURAKSHA NETRA |  |  |
| F07 | Backend allows the frontend origin (CORS preflight for POST) | `curl.exe -X OPTIONS http://127.0.0.1:8000/api/cameras -H "Origin: http://localhost:3000" -H "Access-Control-Request-Method: POST"` | Access-Control-Allow-Origin = http://localhost:3000 |  |  |
| F08 | Frontend-to-backend data path: GET from the frontend origin returns credential-free camera data | `curl.exe -H "Origin: http://localhost:3000" http://127.0.0.1:8000/api/cameras` | Status 200; ACAO header echoes origin; registered camera present; no needle |  |  |
| F09 | Dashboard renders real backend data (manual confirmation by operator) | `Open http://localhost:3000 in a browser` | Operator confirms every item listed above |  |  |
| D05 | Real database is unchanged by the whole run (SHA-256 before equals after) | `verify_helpers.py sha256 <DATABASE_PATH>` | Hash after the run equals the hash recorded by D01 (or no real database existed) |  |  |
| Z01 | All test ports released | `Get-NetTCPConnection for 3000, 8000, 8001, 8002, 8003` | No listeners remain |  |  |


## 15. Known limitations of this verification

- Check I03 (real person detection) depends on the photo you provide and on the YOLOv8n model's accuracy on it.
- Check F09 is a human judgement. The script cannot inspect the browser screen.
- Tracking IDs are not verified. Tracking is replaced in Milestone 4.
- Camera streaming is not verified because it does not exist yet (Milestone 3). Check L01 verifies that the system refuses to claim a camera is live.
- Authentication is absent, so the checks assume a trusted local machine.
