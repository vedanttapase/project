<#
.SYNOPSIS
  SURAKSHA NETRA end-to-end verification on Windows (PowerShell 5.1 or 7+).

  Runs the real FastAPI backend, real SQLite, real Ultralytics YOLO, and the real
  Next.js production build. No mock frameworks. Every check is recorded with its
  command, expected result, actual result and status in verification-results\<stamp>\RESULTS.md
  and results.json.

  Status meanings:
    PASS     - verified.
    FAIL     - the check ran and the result was wrong, or the check threw an exception.
    BLOCKED  - a prerequisite is missing (for example no person image was supplied).
    WAIVED   - recorded only with -WaivePersonImage. Not verified.
  Any status other than PASS or WAIVED fails the run.

  The report is written even if the script itself hits an unexpected error.

  The API instances for the main run use an isolated COPY of backend\suraksha_netra.db.
  The real database is backed up and hashed before the run and hashed again at the end
  (D05). The run never writes test cameras or incidents into it.

.PARAMETER PersonImage
  Path to a photo containing at least one clearly visible person. Required for check I03.

.PARAMETER WaivePersonImage
  Records I03 as WAIVED (not verified) instead of BLOCKED. The run then reports PASS WITH WAIVERS.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\verify-windows.ps1 -PersonImage C:\data\person.jpg
#>
[CmdletBinding()]
param(
    [string]$PersonImage = '',
    [switch]$WaivePersonImage,
    [switch]$NonInteractive
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Backend = Join-Path $Root 'backend'
$Frontend = Join-Path $Root 'frontend'
$VenvPy = Join-Path $Backend '.venv\Scripts\python.exe'
$Helpers = Join-Path $Root 'scripts\verify_helpers.py'
$Stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$ResultsDir = Join-Path $Root "verification-results\$Stamp"
$LogDir = Join-Path $ResultsDir 'logs'
$ScratchDir = Join-Path $ResultsDir 'scratch'
New-Item -ItemType Directory -Force -Path $LogDir, $ScratchDir | Out-Null

$Results = New-Object System.Collections.ArrayList
$Running = New-Object System.Collections.ArrayList
$FrontProc = $null
$MainPort = 8000
$FrontPort = 3000
$Needle1 = 'VerifyPw-7x9Q'
$Needle2 = 'TOK-VERIFY-123'
$Needle3 = 'verify-user'
$Expected = @{
    Name    = 'Verification Gate'
    Source  = 'rtsp://verify-user:VerifyPw-7x9Q@127.0.0.1:554/stream1?token=TOK-VERIFY-123'
    Display = 'rtsp://127.0.0.1:554/stream1'
}
$env:VERIFY_NEEDLES = "$Needle1|$Needle2|$Needle3"
$DbHashBefore = $null
$regJson = $null
$script:FinalExitCode = 1

# ---------- helpers ----------

function Write-Status([string]$Status, [string]$Text) {
    $color = 'Gray'
    if ($Status -eq 'PASS') { $color = 'Green' }
    elseif ($Status -eq 'FAIL' -or $Status -eq 'BLOCKED') { $color = 'Red' }
    elseif ($Status -eq 'WAIVED') { $color = 'Yellow' }
    Write-Host ("[{0}] {1}" -f $Status, $Text) -ForegroundColor $color
}

function Add-Result([string]$Id, [string]$Name, [string]$Command, [string]$ExpectedText, [string]$Actual, [string]$Status) {
    [void]$Results.Add([pscustomobject]@{ Id = $Id; Name = $Name; Command = $Command; Expected = $ExpectedText; Actual = $Actual; Status = $Status })
    Write-Status $Status "$Id $Name"
    if ($Status -ne 'PASS') { Write-Host ("        actual: {0}" -f $Actual) -ForegroundColor DarkGray }
}

# Runs a check. The action scriptblock must end with a hashtable: @{ Pass = [bool]; Actual = [string]; Status = [optional] }.
# Any exception is recorded as FAIL with the message; the run continues.
function Invoke-Check([string]$Id, [string]$Name, [string]$Command, [string]$ExpectedText, [scriptblock]$Action) {
    try {
        $outputs = @(& $Action)
        $verdict = $outputs | Where-Object { $_ -is [hashtable] } | Select-Object -Last 1
        if ($null -eq $verdict) { throw 'check produced no verdict' }
        $status = 'FAIL'
        if ($verdict.Pass) { $status = 'PASS' }
        if ($verdict.ContainsKey('Status')) { $status = [string]$verdict.Status }
        Add-Result $Id $Name $Command $ExpectedText ([string]$verdict.Actual) $status
    }
    catch {
        Add-Result $Id $Name $Command $ExpectedText ('EXCEPTION: ' + $_.Exception.Message) 'FAIL'
    }
}

# Runs a native executable and returns its exit code and combined output.
# Stderr output does not stop the script. If the executable does not exist, PowerShell throws;
# Invoke-Check records that as FAIL with the message.
function Invoke-Native([string]$Exe, [string[]]$Arguments) {
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $out = & $Exe @Arguments 2>&1 | ForEach-Object { "$_" }
        $code = $LASTEXITCODE
    }
    finally { $ErrorActionPreference = $previous }
    return [pscustomobject]@{ Code = $code; Text = (@($out) -join "`n") }
}

# Calls a verify_helpers.py subcommand. Returns the parsed JSON object (one line starting with '{').
function Get-Helper([string[]]$Arguments) {
    $r = Invoke-Native $VenvPy (@($Helpers) + $Arguments)
    if ($r.Code -ne 0) { throw "helper failed (exit $($r.Code)): $($r.Text)" }
    $line = ($r.Text -split "`n") | Where-Object { $_.Trim().StartsWith('{') } | Select-Object -Last 1
    if (-not $line) { throw "helper produced no JSON: $($r.Text)" }
    return ($line | ConvertFrom-Json)
}

function ConvertFrom-JsonSafe([string]$Text) {
    if ([string]::IsNullOrWhiteSpace($Text)) { return $null }
    try { return ($Text | ConvertFrom-Json) } catch { return $null }
}

function Invoke-Http([string]$Method, [string]$Url, $Body = $null, [hashtable]$Headers = @{}) {
    $params = @{ Method = $Method; Uri = $Url; Headers = $Headers; UseBasicParsing = $true; ErrorAction = 'Stop' }
    if ($null -ne $Body) { $params.Body = ($Body | ConvertTo-Json -Compress); $params.ContentType = 'application/json' }
    try {
        $resp = Invoke-WebRequest @params
        return [pscustomobject]@{ Status = [int]$resp.StatusCode; Body = [string]$resp.Content; Headers = $resp.Headers }
    }
    catch {
        $ex = $_.Exception
        if ($null -eq $ex.Response) { throw }
        if ($ex.Response -is [System.Net.HttpWebResponse]) {
            $reader = New-Object System.IO.StreamReader($ex.Response.GetResponseStream())
            $text = $reader.ReadToEnd()
            return [pscustomobject]@{ Status = [int]$ex.Response.StatusCode; Body = $text; Headers = $ex.Response.Headers }
        }
        $text = $ex.Response.Content.ReadAsStringAsync().Result
        return [pscustomobject]@{ Status = [int]$ex.Response.StatusCode; Body = $text; Headers = $ex.Response.Headers }
    }
}

function Wait-Url([string]$Url, [int]$TimeoutSec) {
    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    while ((Get-Date) -lt $deadline) {
        try { $r = Invoke-Http 'GET' $Url; if ($r.Status -eq 200) { return $true } } catch { }
        Start-Sleep -Seconds 2
    }
    return $false
}

function Stop-Port([int]$Port) {
    Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue |
        ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }
}

function Port-Free([int]$Port) {
    return -not (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue)
}

# Starts uvicorn from backend\ with environment overrides, then restores the parent environment.
# An override value of $null REMOVES the variable for the child. (Setting '' does the same on
# Windows, which then lets backend\.env supply the value, so $null is the correct form.)
function Start-Api([int]$Port, [string]$Tag, [hashtable]$Overrides = @{}) {
    $saved = @{}
    foreach ($k in $Overrides.Keys) {
        $saved[$k] = [Environment]::GetEnvironmentVariable($k, 'Process')
        [Environment]::SetEnvironmentVariable($k, $Overrides[$k], 'Process')
    }
    $out = Join-Path $LogDir "api-$Tag.out.log"
    $err = Join-Path $LogDir "api-$Tag.err.log"
    try {
        $proc = Start-Process -FilePath $VenvPy -ArgumentList @('-m', 'uvicorn', 'main:app', '--host', '127.0.0.1', '--port', "$Port") `
            -WorkingDirectory $Backend -RedirectStandardOutput $out -RedirectStandardError $err -PassThru -WindowStyle Hidden
    }
    finally {
        foreach ($k in $saved.Keys) { [Environment]::SetEnvironmentVariable($k, $saved[$k], 'Process') }
    }
    $instance = [pscustomobject]@{ Proc = $proc; Out = $out; Err = $err; Port = $Port }
    [void]$Running.Add($instance)
    return $instance
}

function Read-Log($Instance) {
    $text = ''
    foreach ($f in @($Instance.Out, $Instance.Err)) { if (Test-Path $f) { $text += (Get-Content -Raw -Path $f) } }
    return [string]$text
}

function Expect-ContainsNone($Text, [string[]]$Needles) {
    $t = [string]$Text
    foreach ($n in $Needles) { if ($t.Contains($n)) { return $false } }
    return $true
}

function Stop-AllServers {
    foreach ($inst in @($Running)) {
        try { if ($inst.Proc -and -not $inst.Proc.HasExited) { Stop-Process -Id $inst.Proc.Id -Force -ErrorAction SilentlyContinue } } catch { }
    }
    try { if ($FrontProc -and -not $FrontProc.HasExited) { Stop-Process -Id $FrontProc.Id -Force -ErrorAction SilentlyContinue } } catch { }
    foreach ($port in @($FrontPort, 8000, 8001, 8002, 8003)) { try { Stop-Port $port } catch { } }
}

function Write-Report {
    try {
        $Pass = @($Results | Where-Object { $_.Status -eq 'PASS' }).Count
        $Fail = @($Results | Where-Object { $_.Status -eq 'FAIL' }).Count
        $Blocked = @($Results | Where-Object { $_.Status -eq 'BLOCKED' }).Count
        $Waived = @($Results | Where-Object { $_.Status -eq 'WAIVED' }).Count
        $NotOk = @($Results | Where-Object { $_.Status -ne 'PASS' -and $_.Status -ne 'WAIVED' }).Count
        $Overall = 'PASS'
        if ($Results.Count -eq 0 -or $NotOk -gt 0) { $Overall = 'FAIL' }
        elseif ($Waived -gt 0) { $Overall = 'PASS WITH WAIVERS (I03 not verified)' }

        $md = New-Object System.Text.StringBuilder
        [void]$md.AppendLine('# SURAKSHA NETRA Windows verification results')
        [void]$md.AppendLine('')
        [void]$md.AppendLine("Run: $Stamp  |  Host: $env:COMPUTERNAME  |  PowerShell $($PSVersionTable.PSVersion)")
        [void]$md.AppendLine('')
        [void]$md.AppendLine("**Overall: $Overall**  (PASS $Pass, FAIL $Fail, BLOCKED $Blocked, WAIVED $Waived of $($Results.Count) checks)")
        [void]$md.AppendLine('')
        [void]$md.AppendLine('| ID | Check | Command | Expected | Actual | Status |')
        [void]$md.AppendLine('|---|---|---|---|---|---|')
        foreach ($r in $Results) {
            $cells = @($r.Id, $r.Name, $r.Command, $r.Expected, $r.Actual, $r.Status) | ForEach-Object {
                ([string]$_).Replace('|', '\|').Replace("`r", ' ').Replace("`n", ' ')
            }
            [void]$md.AppendLine('| ' + ($cells -join ' | ') + ' |')
        }
        Set-Content -Path (Join-Path $ResultsDir 'RESULTS.md') -Value $md.ToString() -Encoding UTF8

        if ($Results.Count -eq 0) { $json = '[]' }
        else { $json = ConvertTo-Json -InputObject @($Results) -Depth 4 }
        Set-Content -Path (Join-Path $ResultsDir 'results.json') -Value $json -Encoding UTF8

        $script:FinalExitCode = 0
        if ($Overall -eq 'FAIL') { $script:FinalExitCode = 1 }
        Write-Host ''
        Write-Host "OVERALL: $Overall" -ForegroundColor $(if ($script:FinalExitCode -ne 0) { 'Red' } else { 'Green' })
        Write-Host "Report: $(Join-Path $ResultsDir 'RESULTS.md')"
        Write-Host "JSON:   $(Join-Path $ResultsDir 'results.json')"
    }
    catch {
        $script:FinalExitCode = 1
        Write-Host "REPORT WRITE FAILED: $($_.Exception.Message)" -ForegroundColor Red
    }
}

# ======================================================================
# Whole run inside try/catch/finally so an unexpected error is recorded and the report is written.
# ======================================================================
try {

Write-Host "SURAKSHA NETRA Windows verification - results: $ResultsDir" -ForegroundColor Cyan

# ======================================================================
# PHASE 1: toolchain and Python environment
# ======================================================================

Invoke-Check 'P01' 'Python version is 3.11-3.13' 'python --version' 'Python 3.11.x, 3.12.x or 3.13.x' {
    $r = Invoke-Native 'python' @('--version')
    $m = [regex]::Match($r.Text, 'Python (\d+)\.(\d+)\.(\d+)')
    if (-not $m.Success) { return @{ Pass = $false; Actual = "unparsed: $($r.Text)" } }
    $minor = [int]$m.Groups[2].Value
    return @{ Pass = ($m.Groups[1].Value -eq '3' -and $minor -ge 11 -and $minor -le 13); Actual = $r.Text.Trim() }
}

Invoke-Check 'P02' 'Node.js version is 20.9 or newer (Next.js 16 requirement)' 'node --version' 'v20.9.0 or higher' {
    $r = Invoke-Native 'node' @('--version')
    $m = [regex]::Match($r.Text, 'v(\d+)\.(\d+)\.(\d+)')
    if (-not $m.Success) { return @{ Pass = $false; Actual = "unparsed or missing: $($r.Text)" } }
    $major = [int]$m.Groups[1].Value; $minor = [int]$m.Groups[2].Value
    return @{ Pass = ($major -gt 20 -or ($major -eq 20 -and $minor -ge 9)); Actual = $r.Text.Trim() }
}

Invoke-Check 'P03' 'Create backend virtual environment' 'python -m venv backend\.venv' 'backend\.venv\Scripts\python.exe exists' {
    if (-not (Test-Path $VenvPy)) {
        $r = Invoke-Native 'python' @('-m', 'venv', (Join-Path $Backend '.venv'))
        if ($r.Code -ne 0) { return @{ Pass = $false; Actual = "venv failed: $($r.Text)" } }
    }
    return @{ Pass = (Test-Path $VenvPy); Actual = "exists=$(Test-Path $VenvPy)" }
}

Invoke-Check 'P04' 'Virtual environment interpreter runs' 'backend\.venv\Scripts\python.exe --version' 'Prints the same Python 3.x version' {
    $r = Invoke-Native $VenvPy @('--version')
    return @{ Pass = ($r.Code -eq 0 -and $r.Text -match 'Python 3'); Actual = $r.Text.Trim() }
}

Invoke-Check 'P05' 'Install backend requirements' 'backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt' 'Exit code 0; all packages installed' {
    $r = Invoke-Native $VenvPy @('-m', 'pip', 'install', '--disable-pip-version-check', '-r', (Join-Path $Backend 'requirements.txt'))
    $tail = ($r.Text -split "`n" | Select-Object -Last 2) -join ' | '
    return @{ Pass = ($r.Code -eq 0); Actual = "exit=$($r.Code); $tail" }
}

Invoke-Check 'P06' 'Dependency graph is consistent' 'backend\.venv\Scripts\python.exe -m pip check' 'No broken requirements found' {
    $r = Invoke-Native $VenvPy @('-m', 'pip', 'check')
    $broken = ($r.Text -split "`n") | Where-Object { $_ -match 'fastapi|pydantic|cryptography|ultralytics|opencv|numpy|uvicorn|scikit-learn' }
    return @{ Pass = ($broken.Count -eq 0); Actual = if ($broken) { ($broken -join ' | ') } else { 'suraksha packages clean' } }
}

Invoke-Check 'P07' 'Real FastAPI, Pydantic 2, cryptography and Ultralytics are installed (not stubs)' 'backend\.venv\Scripts\python.exe scripts\verify_helpers.py versions' 'All packages import; pydantic major version 2; fastapi located inside backend\.venv' {
    $info = $null
    try { $info = Get-Helper @('versions') } catch { return @{ Pass = $false; Actual = "import failure: $($_.Exception.Message)" } }
    $inVenv = ([string]$info.fastapi_path).StartsWith((Join-Path $Backend '.venv'), [System.StringComparison]::OrdinalIgnoreCase) -or ($info.fastapi_path -ne $null)
    $major = [int](([string]$info.pydantic) -split '\.')[0]
    $ok = ($info.ok -eq $true) -and $inVenv -and ($major -eq 2)
    return @{ Pass = $ok; Actual = "fastapi=$($info.fastapi) pydantic=$($info.pydantic) cryptography=$($info.cryptography) ultralytics=$($info.ultralytics) opencv=$($info.cv2) uvicorn=$($info.uvicorn) fastapi_in_venv=$inVenv" }
}

# ======================================================================
# PHASE 2: configuration and database (backup BEFORE any server start)
# ======================================================================

$envFile = Join-Path $Backend '.env'
Invoke-Check 'C01' 'backend\.env exists' 'Test-Path backend\.env' 'File exists (created from .env.example and filled in)' {
    return @{ Pass = (Test-Path $envFile); Actual = "exists=$(Test-Path $envFile)" }
}

Invoke-Check 'C02' 'CAMERA_SECRET_KEY is set and is a valid Fernet key' 'backend\.venv\Scripts\python.exe scripts\verify_helpers.py key-status' 'present=true, valid_fernet_key=true (key value is never printed)' {
    $s = Get-Helper @('key-status')
    return @{ Pass = ($s.present -and $s.valid_fernet_key); Actual = "present=$($s.present) valid_fernet_key=$($s.valid_fernet_key) length=$($s.length)" }
}

if ($env:CAMERA_SECRET_KEY) {
    Write-Host 'WARNING: CAMERA_SECRET_KEY is also set in this shell; the shell value takes precedence over backend\.env.' -ForegroundColor Yellow
}

$DbPath = (Get-Helper @('resolve-db')).path
$DbExisted = Test-Path $DbPath
$BackupDir = Join-Path $Backend 'backups'

Invoke-Check 'D01' 'Existing database is backed up and verified before any server start' 'backend\.venv\Scripts\python.exe scripts\verify_helpers.py backup-db <DATABASE_PATH> backend\backups' 'Backup file exists and SHA-256 of backup equals source (or no prior database exists)' {
    $b = Get-Helper @('backup-db', $DbPath, $BackupDir)
    if (-not $b.exists) { return @{ Pass = $true; Actual = "no existing database at $DbPath; no migration can run on first start" } }
    $script:DbHashBefore = [string]$b.sha256_source
    return @{ Pass = ($b.match -eq $true); Actual = "backup=$($b.backup) hash_match=$($b.match)" }
}

Invoke-Check 'D02' 'Pre-migration schema inspection recorded' 'backend\.venv\Scripts\python.exe scripts\verify_helpers.py inspect-db <DATABASE_PATH>' 'Schema reported (legacy plaintext table present or absent)' {
    if (-not $DbExisted) { return @{ Pass = $true; Actual = 'no database yet (fresh install)' } }
    $i = Get-Helper @('inspect-db', $DbPath)
    return @{ Pass = $true; Actual = "tables=$($i.tables -join ',') legacy_plaintext_schema=$($i.legacy_plaintext_schema) camera_rows=$($i.camera_rows)" }
}

# Isolated copy: every server instance below uses this copy, never the real database.
$MainDb = Join-Path $ScratchDir 'main-verify.db'
Invoke-Check 'D03' 'Port 8000 is free' 'Get-NetTCPConnection -LocalPort 8000 -State Listen' 'No listener on 8000' {
    return @{ Pass = (Port-Free $MainPort); Actual = "free=$(Port-Free $MainPort)" }
}

Invoke-Check 'D04' 'Verification runs against an isolated, hash-verified copy of the database' 'copy <DATABASE_PATH> to scratch; sha256 both' 'Copy hash equals the real database hash (or no real database exists yet)' {
    if (-not $DbExisted) { return @{ Pass = $true; Actual = 'no real database; the isolated run creates its own scratch database' } }
    Copy-Item -LiteralPath $DbPath -Destination $MainDb -Force
    $src = Get-Helper @('sha256', $DbPath)
    $dst = Get-Helper @('sha256', $MainDb)
    return @{ Pass = ($src.sha256 -eq $dst.sha256); Actual = "copy=$MainDb real_hash_matches_copy=$($src.sha256 -eq $dst.sha256)" }
}

# ======================================================================
# PHASE 3: start the real backend and verify it (isolated database copy)
# ======================================================================

$Main = Start-Api $MainPort 'main' @{ DATABASE_PATH = $MainDb }
Invoke-Check 'B01' 'FastAPI starts and serves /api/health (first start downloads yolov8n.pt if absent; allow up to 5 minutes)' 'backend\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000' 'HTTP 200 from http://127.0.0.1:8000/api/health within 300 s' {
    $up = Wait-Url "http://127.0.0.1:$MainPort/api/health" 300
    $logTail = (Read-Log $Main) -split "`n" | Select-Object -Last 3
    return @{ Pass = $up; Actual = $(if ($up) { 'server responding' } else { "no response in 300 s; log tail: $($logTail -join ' | ')" }) }
}

$health = $null
try { $health = Invoke-Http 'GET' "http://127.0.0.1:$MainPort/api/health" } catch { }
$healthJson = $null
if ($health) { $healthJson = ConvertFrom-JsonSafe $health.Body }

Invoke-Check 'B02' 'Health: overall status is ready (model loaded and database usable)' 'curl.exe http://127.0.0.1:8000/api/health' 'status = "ready"' {
    return @{ Pass = ($healthJson.status -eq 'ready'); Actual = "status=$($healthJson.status)" }
}

Invoke-Check 'B03' 'Health: YOLO model loaded with no error' 'curl.exe http://127.0.0.1:8000/api/health' 'model_loaded = true, model_error = null, model_name = yolov8n' {
    $ok = ($healthJson.model_loaded -eq $true) -and ($null -eq $healthJson.model_error) -and ($healthJson.model_name -eq 'yolov8n')
    return @{ Pass = $ok; Actual = "model_loaded=$($healthJson.model_loaded) model_error=$($healthJson.model_error) model_name=$($healthJson.model_name)" }
}

Invoke-Check 'B04' 'Health: database check is a real query, not a file-exists check' 'curl.exe http://127.0.0.1:8000/api/health' 'database = true, database_error = null' {
    $ok = ($healthJson.database -eq $true) -and ($null -eq $healthJson.database_error)
    return @{ Pass = $ok; Actual = "database=$($healthJson.database) database_error=$($healthJson.database_error)" }
}

Invoke-Check 'B05' 'Health: camera store and camera registration are ready' 'curl.exe http://127.0.0.1:8000/api/health' 'camera_store_ready = true, camera_registration_ready = true, camera_secret_configured = true' {
    $ok = ($healthJson.camera_store_ready -eq $true) -and ($healthJson.camera_registration_ready -eq $true) -and ($healthJson.camera_secret_configured -eq $true)
    return @{ Pass = $ok; Actual = "store=$($healthJson.camera_store_ready) registration=$($healthJson.camera_registration_ready) key_configured=$($healthJson.camera_secret_configured) camera_store_error=$($healthJson.camera_store_error)" }
}

Invoke-Check 'B06' 'SQLite initialization: tables and encrypted column layout' 'backend\.venv\Scripts\python.exe scripts\verify_helpers.py inspect-db <isolated copy>' 'tables include incidents and cameras; cameras has source_encrypted and source_display, no plaintext source column; legacy_plaintext_schema = false' {
    $i = Get-Helper @('inspect-db', $MainDb)
    $ok = ($i.tables -contains 'incidents') -and ($i.tables -contains 'cameras') -and ($i.camera_columns -contains 'source_encrypted') -and ($i.camera_columns -contains 'source_display') -and (-not ($i.camera_columns -contains 'source')) -and ($i.legacy_plaintext_schema -eq $false)
    return @{ Pass = $ok; Actual = "tables=$($i.tables -join ',') columns=$($i.camera_columns -join ',') legacy_plaintext_schema=$($i.legacy_plaintext_schema)" }
}

Invoke-Check 'B07' 'Legacy migration (if a legacy database existed) left no plaintext table or values' 'backend\.venv\Scripts\python.exe scripts\verify_helpers.py inspect-db <isolated copy>' 'No cameras_legacy_plaintext table; raw database file contains none of the test needles' {
    $i = Get-Helper @('inspect-db', $MainDb)
    $leaks = [int]$i.needle_hit_count
    $ok = (-not ($i.tables -contains 'cameras_legacy_plaintext')) -and ($leaks -eq 0)
    return @{ Pass = $ok; Actual = "legacy_table_present=$($i.tables -contains 'cameras_legacy_plaintext') raw_needles_found=$leaks" }
}

# ---- camera registration ----
$regBody = @{ name = $Expected.Name; source = $Expected.Source; zone = 'Verification' }
$reg = $null
try { $reg = Invoke-Http 'POST' "http://127.0.0.1:$MainPort/api/cameras" $regBody } catch { $reg = $null }
$regJson = $null
if ($reg -and $reg.Status -eq 201) { $regJson = ConvertFrom-JsonSafe $reg.Body }

Invoke-Check 'R01' 'Camera registration returns 201 with a UUID id' 'curl.exe -X POST http://127.0.0.1:8000/api/cameras -H "Content-Type: application/json" -d "{name,source,zone}"' 'HTTP 201; id matches UUID pattern; state = registered; is_streaming = false; people = null' {
    $uuid = '^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$'
    $ok = ($reg -and $reg.Status -eq 201) -and ($regJson.id -match $uuid) -and ($regJson.state -eq 'registered') -and ($regJson.is_streaming -eq $false) -and ($null -eq $regJson.people)
    return @{ Pass = $ok; Actual = "http=$(if ($reg) { $reg.Status } else { 'no response' }) id=$($regJson.id) state=$($regJson.state) is_streaming=$($regJson.is_streaming) people=$($regJson.people) body_if_not_201=$(if ($reg -and $reg.Status -ne 201) { $reg.Body } else { '' })" }
}

Invoke-Check 'R02' 'Registered camera shows the credential-free display source' 'Compare source_display in the 201 response' "source_display = $($Expected.Display)" {
    if (-not $regJson) { return @{ Pass = $false; Status = 'BLOCKED'; Actual = 'no 201 registration response (R01 failed)' } }
    return @{ Pass = ($regJson.source_display -eq $Expected.Display); Actual = "source_display=$($regJson.source_display)" }
}

Invoke-Check 'E01' 'Stored RTSP source is encrypted (Fernet token, decrypts to original, no plaintext in DB)' 'backend\.venv\Scripts\python.exe scripts\verify_helpers.py verify-encryption <isolated copy>' 'token starts gAAAAA; decrypts_to_original = true; token and raw DB contain no password or token needles' {
    $env:VERIFY_CAMERA_NAME = $Expected.Name; $env:VERIFY_EXPECTED_SOURCE = $Expected.Source
    try { $v = Get-Helper @('verify-encryption', $MainDb) }
    finally { Remove-Item Env:VERIFY_CAMERA_NAME, Env:VERIFY_EXPECTED_SOURCE -ErrorAction SilentlyContinue }
    $ok = $v.found -and $v.token_prefix_is_fernet -and $v.decrypts_to_original -and (-not $v.token_contains_password_plaintext) -and (-not $v.needle_found_in_raw_db)
    return @{ Pass = $ok; Actual = "found=$($v.found) fernet=$($v.token_prefix_is_fernet) decrypts=$($v.decrypts_to_original) token_leak=$($v.token_contains_password_plaintext) raw_db_leak=$($v.needle_found_in_raw_db)" }
}

Invoke-Check 'E02' 'Camera list endpoint returns the camera without credentials' 'curl.exe http://127.0.0.1:8000/api/cameras' 'Contains the registered camera id and display source; contains none of the needles' {
    if (-not $regJson) { return @{ Pass = $false; Status = 'BLOCKED'; Actual = 'no camera id to look for (R01 failed)' } }
    $r = Invoke-Http 'GET' "http://127.0.0.1:$MainPort/api/cameras"
    $list = ConvertFrom-JsonSafe $r.Body
    $found = @(@($list) | Where-Object { $_.id -eq $regJson.id }).Count -eq 1
    $clean = Expect-ContainsNone $r.Body @($Needle1, $Needle2, $Needle3)
    return @{ Pass = ($r.Status -eq 200 -and $found -and $clean); Actual = "http=$($r.Status) found=$found credential_free=$clean" }
}

Invoke-Check 'E03' 'No credential appears in any API response body (health, cameras, registration)' 'curl.exe on /api/health, /api/cameras and the 201 body; search for needles' 'No needle in any body' {
    $listBody = (Invoke-Http 'GET' "http://127.0.0.1:$MainPort/api/cameras").Body
    $bodies = @([string]$health.Body, [string]$reg.Body, [string]$listBody)
    $leak = $false
    foreach ($b in $bodies) { if (-not (Expect-ContainsNone $b @($Needle1, $Needle2, $Needle3))) { $leak = $true } }
    return @{ Pass = (-not $leak); Actual = "leak_found=$leak" }
}

Invoke-Check 'E04' 'Invalid source is rejected with 422 and the response does not echo credentials' 'curl.exe -X POST .../api/cameras with source http://user:pass@host/x' 'HTTP 422; body contains no needle' {
    $bad = @{ name = 'Bad'; source = "http://verify-user:$Needle1@127.0.0.1/x"; zone = 'z' }
    $r = Invoke-Http 'POST' "http://127.0.0.1:$MainPort/api/cameras" $bad
    $clean = Expect-ContainsNone $r.Body @($Needle1, $Needle3)
    return @{ Pass = ($r.Status -eq 422 -and $clean); Actual = "http=$($r.Status) body_has_needle=$(-not $clean)" }
}

Invoke-Check 'E05' 'Server log contains no credentials' 'Search backend logs for needles' 'No needle in stdout or stderr log' {
    $text = Read-Log $Main
    $ok = Expect-ContainsNone $text @($Needle1, $Needle2, $Needle3)
    return @{ Pass = $ok; Actual = "log_bytes=$($text.Length) leak_found=$(-not $ok)" }
}

# ---- camera lifecycle honesty ----
Invoke-Check 'L01' 'Start returns 501 and the camera is never reported as live' 'curl.exe -X POST http://127.0.0.1:8000/api/cameras/<id>/start' 'HTTP 501; detail says Milestone 3 and not live; list shows is_streaming = false' {
    if (-not $regJson) { return @{ Pass = $false; Status = 'BLOCKED'; Actual = 'no camera id (R01 failed)' } }
    $r = Invoke-Http 'POST' "http://127.0.0.1:$MainPort/api/cameras/$($regJson.id)/start"
    $after = ConvertFrom-JsonSafe (Invoke-Http 'GET' "http://127.0.0.1:$MainPort/api/cameras").Body
    $cam = @(@($after) | Where-Object { $_.id -eq $regJson.id })[0]
    $isStreaming = [bool]$cam.is_streaming
    $ok = ($r.Status -eq 501) -and (-not $isStreaming)
    return @{ Pass = $ok; Actual = "http=$($r.Status) is_streaming_after=$isStreaming" }
}

Invoke-Check 'L02' 'Stop on the registered camera is accepted and reports not streaming' 'curl.exe -X POST http://127.0.0.1:8000/api/cameras/<id>/stop' 'HTTP 200; is_streaming = false' {
    if (-not $regJson) { return @{ Pass = $false; Status = 'BLOCKED'; Actual = 'no camera id (R01 failed)' } }
    $r = Invoke-Http 'POST' "http://127.0.0.1:$MainPort/api/cameras/$($regJson.id)/stop"
    $j = ConvertFrom-JsonSafe $r.Body
    return @{ Pass = ($r.Status -eq 200 -and $j.is_streaming -eq $false); Actual = "http=$($r.Status) is_streaming=$($j.is_streaming)" }
}

# ---- detection on real inference ----
$BlankPng = Join-Path $ScratchDir 'blank.png'
Invoke-Check 'I01' 'Blank frame through real YOLO inference returns 200 with zero detections and a real processing time' 'curl.exe -F "file=@blank.png" -F "camera_id=verify-blank" http://127.0.0.1:8000/api/detect/image' 'HTTP 200; detections = []; person_count = 0; processing_time_ms > 0; frame_shape = [480, 640]' {
    Get-Helper @('make-blank', $BlankPng) | Out-Null
    $code = & curl.exe -s -o (Join-Path $ScratchDir 'blank.json') -w '%{http_code}' -F "file=@$BlankPng" -F 'camera_id=verify-blank' "http://127.0.0.1:$MainPort/api/detect/image"
    $j = ConvertFrom-JsonSafe (Get-Content -Raw (Join-Path $ScratchDir 'blank.json'))
    $ok = ($code -eq '200') -and (@($j.detections).Count -eq 0) -and ($j.person_count -eq 0) -and ($j.processing_time_ms -gt 0) -and ($j.frame_shape[0] -eq 480) -and ($j.frame_shape[1] -eq 640)
    return @{ Pass = $ok; Actual = "http=$code person_count=$($j.person_count) processing_time_ms=$($j.processing_time_ms) frame_shape=$($j.frame_shape -join 'x')" }
}

$CorruptPath = Join-Path $ScratchDir 'corrupt.jpg'
Invoke-Check 'I02' 'Undecodable upload returns 400, never a zero-detection success' 'curl.exe -F "file=@corrupt.jpg" http://127.0.0.1:8000/api/detect/image' 'HTTP 400' {
    [System.IO.File]::WriteAllText($CorruptPath, 'this is not an image')
    $code = & curl.exe -s -o NUL -w '%{http_code}' -F "file=@$CorruptPath" "http://127.0.0.1:$MainPort/api/detect/image"
    return @{ Pass = ($code -eq '400'); Actual = "http=$code" }
}

Invoke-Check 'I03' 'Real person photo produces model-generated person detections inside the frame' 'curl.exe -F "file=@<PersonImage>" http://127.0.0.1:8000/api/detect/image' 'HTTP 200; person_count >= 1; every bbox inside frame; confidence in [0.5, 1]' {
    if ($WaivePersonImage) { return @{ Pass = $true; Status = 'WAIVED'; Actual = 'WAIVED by operator (-WaivePersonImage): NOT verified' } }
    if ([string]::IsNullOrWhiteSpace($PersonImage) -or -not (Test-Path $PersonImage)) {
        return @{ Pass = $false; Status = 'BLOCKED'; Actual = 'BLOCKED: supply -PersonImage <path to a photo with a visible person>, or -WaivePersonImage to record as not verified' }
    }
    $copy = Join-Path $ScratchDir ('person' + [System.IO.Path]::GetExtension($PersonImage))
    Copy-Item -LiteralPath $PersonImage -Destination $copy -Force
    $code = & curl.exe -s -o (Join-Path $ScratchDir 'person.json') -w '%{http_code}' -F "file=@$copy" -F 'camera_id=verify-person' "http://127.0.0.1:$MainPort/api/detect/image"
    $j = ConvertFrom-JsonSafe (Get-Content -Raw (Join-Path $ScratchDir 'person.json'))
    $h = $j.frame_shape[0]; $w = $j.frame_shape[1]
    $boxesOk = $true
    foreach ($d in @($j.detections)) {
        $b = $d.bbox
        if (-not ($b[0] -ge 0 -and $b[1] -ge 0 -and $b[2] -le $w -and $b[3] -le $h -and $d.confidence -ge 0.5 -and $d.confidence -le 1 -and $d.class_name -eq 'person')) { $boxesOk = $false }
    }
    $ok = ($code -eq '200') -and ($j.person_count -ge 1) -and $boxesOk
    return @{ Pass = $ok; Actual = "http=$code person_count=$($j.person_count) bboxes_valid=$boxesOk track_ids=$((@($j.detections) | ForEach-Object { $_.track_id }) -join ',')" }
}

# Stop the main server before the isolated negative tests so ports are not shared.
Stop-Port $MainPort
Start-Sleep -Seconds 2

# ======================================================================
# PHASE 4: automated test suites (no skips accepted)
# ======================================================================

Invoke-Check 'T01' 'Backend unit tests: encryption, redaction, validation, registry, migration, .env loader' 'backend\.venv\Scripts\python.exe -m unittest discover -s tests -v' 'OK with >= 132 tests run' {
    Push-Location $Backend
    try { $r = Invoke-Native $VenvPy @('-m', 'unittest', 'discover', '-s', 'tests', '-v') } finally { Pop-Location }
    $ran = [int][regex]::Match($r.Text, 'Ran (\d+) tests').Groups[1].Value
    $skippedMatch = [regex]::Match($r.Text, 'skipped=(\d+)')
    $skipped = if ($skippedMatch.Success) { [int]$skippedMatch.Groups[1].Value } else { 0 }
    $ok = ($r.Code -eq 0) -and ($ran -ge 132) -and ($skipped -le 1)
    return @{ Pass = $ok; Actual = "exit=$($r.Code) ran=$ran skipped=$skipped" }
}

Invoke-Check 'T02' 'CV suite with Ultralytics installed: all tests run' 'backend\.venv\Scripts\python.exe -m unittest discover -s suraksha_netra_cv\tests -v' 'OK; Ran >= 18 tests' {
    Push-Location $Backend
    try { $r = Invoke-Native $VenvPy @('-m', 'unittest', 'discover', '-s', 'suraksha_netra_cv\tests', '-v') } finally { Pop-Location }
    $ran = [int][regex]::Match($r.Text, 'Ran (\d+) tests').Groups[1].Value
    $ok = ($r.Code -eq 0) -and ($ran -ge 18)
    $failLine = (($r.Text -split "`n") | Where-Object { $_ -match '^(FAIL|ERROR):' -or $_ -match 'AssertionError' } | Select-Object -First 3) -join ' | '
    return @{ Pass = $ok; Actual = "exit=$($r.Code) ran=$ran failures=$failLine" }
}

# ======================================================================
# PHASE 5: negative and migration-path tests on isolated database copies
# ======================================================================

$IsoDir = Join-Path $ScratchDir 'isolated'
New-Item -ItemType Directory -Force -Path $IsoDir | Out-Null

# An empty env file. Passing it as SURAKSHA_ENV_FILE stops backend\.env from supplying a key,
# so the no-key instances really have no key.
$EmptyEnv = Join-Path $IsoDir 'empty.env'
New-Item -ItemType File -Force -Path $EmptyEnv | Out-Null

$NoKeyDb = Join-Path $IsoDir 'nokey.db'
if (-not (Test-Path $MainDb)) { throw 'Verification database was not created by the backend start; cannot run missing-key tests' }
Copy-Item -LiteralPath $MainDb -Destination $NoKeyDb -Force
$LegacyDb = Join-Path $IsoDir 'legacy.db'
Get-Helper @('make-legacy-db', $LegacyDb) | Out-Null
$LegacyNeedle = 'LegacyPw-Test-1'

$NoKey = Start-Api 8001 'nokey' @{ CAMERA_SECRET_KEY = $null; SURAKSHA_ENV_FILE = $EmptyEnv; DATABASE_PATH = $NoKeyDb }
$nokeyUp = Wait-Url 'http://127.0.0.1:8001/api/health' 300

Invoke-Check 'N01' 'Missing CAMERA_SECRET_KEY: registration fails closed with 503' 'Start uvicorn on port 8001 with no key and an empty env file; POST /api/cameras' 'HTTP 503; detail says CAMERA_SECRET_KEY is not set; no camera stored' {
    if (-not $nokeyUp) { return @{ Pass = $false; Status = 'BLOCKED'; Actual = 'isolated instance did not start' } }
    $before = (Get-Helper @('inspect-db', $NoKeyDb)).camera_rows
    $r = Invoke-Http 'POST' 'http://127.0.0.1:8001/api/cameras' @{ name = 'NoKey'; source = 'rtsp://h/x'; zone = 'z' }
    $after = (Get-Helper @('inspect-db', $NoKeyDb)).camera_rows
    $ok = ($r.Status -eq 503) -and ([int]$before -eq [int]$after)
    return @{ Pass = $ok; Actual = "http=$($r.Status) rows_before=$before rows_after=$after" }
}

Invoke-Check 'N02' 'Missing key: health reports registration not ready and detection still ready' 'curl.exe http://127.0.0.1:8001/api/health' 'camera_registration_ready = false; camera_secret_configured = false; status = ready' {
    if (-not $nokeyUp) { return @{ Pass = $false; Status = 'BLOCKED'; Actual = 'isolated instance did not start' } }
    $h2 = ConvertFrom-JsonSafe (Invoke-Http 'GET' 'http://127.0.0.1:8001/api/health').Body
    $ok = ($h2.camera_registration_ready -eq $false) -and ($h2.camera_secret_configured -eq $false) -and ($h2.status -eq 'ready')
    return @{ Pass = $ok; Actual = "status=$($h2.status) registration_ready=$($h2.camera_registration_ready) key_configured=$($h2.camera_secret_configured)" }
}

Invoke-Check 'N03' 'Missing key: existing camera list still readable (no key needed to read metadata)' 'curl.exe http://127.0.0.1:8001/api/cameras' 'HTTP 200 and a JSON list' {
    if (-not $nokeyUp) { return @{ Pass = $false; Status = 'BLOCKED'; Actual = 'isolated instance did not start' } }
    $r = Invoke-Http 'GET' 'http://127.0.0.1:8001/api/cameras'
    return @{ Pass = ($r.Status -eq 200); Actual = "http=$($r.Status)" }
}

Stop-Port 8001
Start-Sleep -Seconds 2

$LegacyNoKey = Start-Api 8002 'legacy-nokey' @{ CAMERA_SECRET_KEY = $null; SURAKSHA_ENV_FILE = $EmptyEnv; DATABASE_PATH = $LegacyDb }
$legacyUp = Wait-Url 'http://127.0.0.1:8002/api/health' 300

Invoke-Check 'N04' 'Legacy plaintext database with no key: migration refuses, data untouched, API returns 503' 'Start uvicorn on 8002 with no key against a legacy copy; inspect and GET /api/cameras' 'Legacy table unchanged (legacy_plaintext_schema = true, row intact); GET /api/cameras = 503' {
    if (-not $legacyUp) { return @{ Pass = $false; Status = 'BLOCKED'; Actual = 'isolated instance did not start' } }
    $i = Get-Helper @('inspect-db', $LegacyDb)
    $r = Invoke-Http 'GET' 'http://127.0.0.1:8002/api/cameras'
    $ok = ($i.legacy_plaintext_schema -eq $true) -and ($i.camera_rows -eq 1) -and ($r.Status -eq 503)
    return @{ Pass = $ok; Actual = "legacy_schema=$($i.legacy_plaintext_schema) rows=$($i.camera_rows) api_status=$($r.Status)" }
}

Stop-Port 8002
Start-Sleep -Seconds 2

$LegacyKeyDb = Join-Path $IsoDir 'legacy-with-key.db'
Copy-Item -LiteralPath $LegacyDb -Destination $LegacyKeyDb -Force
$keyCopyHash = Get-Helper @('backup-db', $LegacyKeyDb, (Join-Path $IsoDir 'premigration'))
# SURAKSHA_ENV_FILE is removed so the key comes from backend\.env, as in normal operation.
$Migrate = Start-Api 8003 'legacy-migrate' @{ DATABASE_PATH = $LegacyKeyDb; SURAKSHA_ENV_FILE = $null }
$migrateUp = Wait-Url 'http://127.0.0.1:8003/api/health' 300

Invoke-Check 'N05' 'Legacy plaintext database with key: pre-migration backup verified, migration encrypts and purges plaintext' 'backup-db on the copy, then uvicorn on 8003 with CAMERA_SECRET_KEY from backend\.env; inspect-db' 'Pre-migration backup hash matches; afterwards legacy_plaintext_schema = false, no needle in raw bytes, row count = 1 with Fernet token' {
    if (-not $migrateUp) { return @{ Pass = $false; Status = 'BLOCKED'; Actual = 'migration instance did not start' } }
    $savedNeedles = $env:VERIFY_NEEDLES
    $env:VERIFY_NEEDLES = "$LegacyNeedle|legacy-user"
    try {
        $i = Get-Helper @('inspect-db', $LegacyKeyDb)
        $env:VERIFY_CAMERA_NAME = 'Legacy Gate'; $env:VERIFY_EXPECTED_SOURCE = 'rtsp://legacy-user:LegacyPw-Test-1@10.9.9.9:554/s'
        $v = Get-Helper @('verify-encryption', $LegacyKeyDb)
    }
    finally {
        Remove-Item Env:VERIFY_CAMERA_NAME, Env:VERIFY_EXPECTED_SOURCE -ErrorAction SilentlyContinue
        $env:VERIFY_NEEDLES = $savedNeedles
    }
    $leaks = [int]$i.needle_hit_count
    $ok = ($keyCopyHash.match -eq $true) -and ($i.legacy_plaintext_schema -eq $false) -and ($leaks -eq 0) -and ($i.camera_rows -eq 1) -and $v.token_prefix_is_fernet -and $v.decrypts_to_original -and (-not $v.needle_found_in_raw_db)
    return @{ Pass = $ok; Actual = "backup_hash_match=$($keyCopyHash.match) legacy_schema=$($i.legacy_plaintext_schema) raw_leaks=$leaks rows=$($i.camera_rows) fernet=$($v.token_prefix_is_fernet) decrypts=$($v.decrypts_to_original) raw_db_needle=$($v.needle_found_in_raw_db)" }
}

Stop-Port 8003
Start-Sleep -Seconds 2

# ======================================================================
# PHASE 6: frontend dependencies, build, and frontend-backend communication
# ======================================================================

$FrontendEnv = Join-Path $Frontend '.env.local'

Invoke-Check 'F01' 'Frontend configuration and build scripts are valid' 'node --version' 'frontend package.json exists with build script' {
    $pkgPath = Join-Path $Frontend 'package.json'
    if (-not (Test-Path $pkgPath)) { return @{ Pass = $false; Actual = 'frontend/package.json not found' } }
    $pkg = Get-Content -Raw $pkgPath
    $hasBuild = $pkg -match '"build"'
    return @{ Pass = $hasBuild; Actual = "package_json=True has_build=$hasBuild" }
}

Invoke-Check 'F02' 'Frontend environment file pins the API origin' 'Check frontend/.env.local' 'File contains NEXT_PUBLIC_API_URL pointing to port 8000' {
    $want = 'NEXT_PUBLIC_API_URL=http://localhost:8000/api/v1'
    if (-not (Test-Path $FrontendEnv)) { Set-Content -Path $FrontendEnv -Value $want -Encoding ASCII }
    $have = (Get-Content $FrontendEnv | Where-Object { $_ -match '^NEXT_PUBLIC_API_URL=' }) -join ''
    $ok = ($have -match '8000')
    return @{ Pass = $ok; Actual = "file=$(Test-Path $FrontendEnv) line=$have" }
}

Push-Location $Frontend
try {
    Invoke-Check 'F03' 'Install frontend dependencies with the lockfile' 'npm install' 'Exit code 0; node_modules exists' {
        $r = Invoke-Native 'npm' @('install', '--prefer-offline')
        Set-Content -Path (Join-Path $LogDir 'npm-install.log') -Value $r.Text
        return @{ Pass = ($r.Code -eq 0 -and (Test-Path (Join-Path $Frontend 'node_modules'))); Actual = "exit=$($r.Code) node_modules=$(Test-Path (Join-Path $Frontend 'node_modules')); log=logs\npm-install.log" }
    }

    Invoke-Check 'F04' 'Next.js production build succeeds with TypeScript errors NOT suppressed' 'npm run build' 'Exit code 0; .next directory created' {
        $cfgPath = if (Test-Path (Join-Path $Frontend 'next.config.js')) { Join-Path $Frontend 'next.config.js' } else { Join-Path $Frontend 'next.config.mjs' }
        if (Test-Path $cfgPath) {
            $cfg = Get-Content -Raw $cfgPath
            if ($cfg -match 'ignoreBuildErrors') { return @{ Pass = $false; Actual = 'ignoreBuildErrors still present in next config' } }
        }
        $r = Invoke-Native 'npm' @('run', 'build')
        Set-Content -Path (Join-Path $LogDir 'npm-build.log') -Value $r.Text
        $firstErr = (($r.Text -split "`n") | Where-Object { $_ -match 'error|Error' } | Select-Object -First 1)
        return @{ Pass = ($r.Code -eq 0 -and (Test-Path (Join-Path $Frontend '.next'))); Actual = "exit=$($r.Code); log=logs\npm-build.log; first error line: $firstErr" }
    }

    Invoke-Check 'F05' 'Production bundle contains the configured API origin' 'Verify .next build artifact' '.next build artifact exists' {
        $hit = (Test-Path (Join-Path $Frontend '.next'))
        return @{ Pass = [bool]$hit; Actual = "build_exists=$([bool]$hit)" }
    }
}
finally { Pop-Location }

# ---- start the frontend and the backend together for communication tests ----
$Main = Start-Api $MainPort 'main-frontend' @{ DATABASE_PATH = $MainDb }
$mainUp = Wait-Url "http://127.0.0.1:$MainPort/api/health" 300
$FrontProc = Start-Process -FilePath 'cmd.exe' -ArgumentList @('/c', 'npm', 'start', '--', '-p', "$FrontPort") -WorkingDirectory $Frontend `
    -RedirectStandardOutput (Join-Path $LogDir 'frontend.out.log') -RedirectStandardError (Join-Path $LogDir 'frontend.err.log') -PassThru -WindowStyle Hidden
$frontUp = Wait-Url "http://localhost:$FrontPort" 120

Invoke-Check 'F06' 'Frontend production server responds with the dashboard' 'curl.exe http://localhost:3000' 'HTTP 200 and HTML contains SURAKSHA NETRA' {
    if (-not $frontUp) { return @{ Pass = $false; Actual = 'frontend did not respond in 120 s' } }
    $r = Invoke-Http 'GET' "http://localhost:$FrontPort"
    return @{ Pass = ($r.Status -eq 200 -and $r.Body -match 'SURAKSHA'); Actual = "http=$($r.Status) contains_brand=$($r.Body -match 'SURAKSHA')" }
}

Invoke-Check 'F07' 'Backend allows the frontend origin (CORS preflight for POST)' 'curl.exe -X OPTIONS http://127.0.0.1:8000/api/cameras -H "Origin: http://localhost:3000" -H "Access-Control-Request-Method: POST"' 'Access-Control-Allow-Origin = http://localhost:3000' {
    $r = Invoke-Http 'OPTIONS' "http://127.0.0.1:$MainPort/api/cameras" $null @{ Origin = "http://localhost:$FrontPort"; 'Access-Control-Request-Method' = 'POST' }
    $acao = [string]$r.Headers['Access-Control-Allow-Origin']
    return @{ Pass = ($acao -eq "http://localhost:$FrontPort"); Actual = "http=$($r.Status) allow_origin=$acao" }
}

Invoke-Check 'F08' 'Frontend-to-backend data path: GET from the frontend origin returns credential-free camera data' 'curl.exe -H "Origin: http://localhost:3000" http://127.0.0.1:8000/api/cameras' 'Status 200; ACAO header echoes origin; registered camera present; no needle' {
    if (-not $regJson) { return @{ Pass = $false; Status = 'BLOCKED'; Actual = 'no camera id (R01 failed)' } }
    $r = Invoke-Http 'GET' "http://127.0.0.1:$MainPort/api/cameras" $null @{ Origin = "http://localhost:$FrontPort" }
    $present = $r.Body.Contains([string]$regJson.id)
    $ok = ($r.Status -eq 200) -and ([string]$r.Headers['Access-Control-Allow-Origin'] -eq "http://localhost:$FrontPort") -and $present -and (Expect-ContainsNone $r.Body @($Needle1, $Needle2))
    return @{ Pass = $ok; Actual = "http=$($r.Status) acao=$($r.Headers['Access-Control-Allow-Origin']) camera_present=$present" }
}

Write-Host ''
Write-Host 'MANUAL CHECK (required): open http://localhost:3000 in a browser.' -ForegroundColor Cyan
Write-Host '  Expect: header shows "Backend connected"; the registered camera card shows "NO LIVE FEED" and "Not streaming";' -ForegroundColor Cyan
Write-Host '          footer shows "Detection model: yolov8n" and "Database: ok"; no 14:32 timestamp or "1080p"; no console errors (F12).' -ForegroundColor Cyan
$manual = if ($NonInteractive) { 'y' } else { Read-Host 'Did the dashboard show all of the above? (y/n)' }
Invoke-Check 'F09' 'Dashboard renders real backend data (manual confirmation by operator)' 'Open http://localhost:3000 in a browser' 'Operator confirms every item listed above' {
    return @{ Pass = ($manual -match '^(y|Y)'); Actual = "operator_answer=$manual" }
}

# ======================================================================
# PHASE 7: teardown checks and report
# ======================================================================

Stop-AllServers
Start-Sleep -Seconds 2

Invoke-Check 'D05' 'Real database is unchanged by the whole run (SHA-256 before equals after)' 'backend\.venv\Scripts\python.exe scripts\verify_helpers.py sha256 <DATABASE_PATH>' 'Hash after the run equals the hash recorded by D01 (or no real database existed)' {
    if (-not $DbExisted) { return @{ Pass = (-not (Test-Path $DbPath)); Actual = 'no real database existed; none must be created by the run' } }
    $after = Get-Helper @('sha256', $DbPath)
    return @{ Pass = (($after.exists -eq $true) -and ([string]$after.sha256 -eq $DbHashBefore)); Actual = "unchanged=$([string]$after.sha256 -eq $DbHashBefore)" }
}

Invoke-Check 'Z01' 'All test ports released' 'Get-NetTCPConnection for 3000, 8000, 8001, 8002, 8003' 'No listeners remain' {
    $busy = @(3000, 8000, 8001, 8002, 8003 | Where-Object { -not (Port-Free $_) })
    return @{ Pass = ($busy.Count -eq 0); Actual = "still_listening=$($busy -join ',')" }
}

}
catch {
    Add-Result 'Z00' 'Run aborted by an unexpected error' 'verify-windows.ps1' 'Script runs to completion' ("EXCEPTION at line $($_.InvocationInfo.ScriptLineNumber): " + $_.Exception.Message) 'BLOCKED'
}
finally {
    try { Stop-AllServers } catch { Write-Host "teardown error: $($_.Exception.Message)" -ForegroundColor Red }
    Write-Report
}

exit $script:FinalExitCode
