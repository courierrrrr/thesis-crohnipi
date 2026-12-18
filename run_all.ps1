$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$env:HF_HUB_DISABLE_PROGRESS_BARS = "1"
$py = ".\.venv312\Scripts\python.exe"
$log = Join-Path $PSScriptRoot "run_log.txt"

function Invoke-Step($name, [string[]]$scriptArgs) {
    "=== $name  $(Get-Date -Format 'yyyy-MM-dd HH:mm') ===" | Out-File $log -Append -Encoding utf8
    cmd /c "$py $($scriptArgs -join ' ') >> `"$log`" 2>&1"
    if ($LASTEXITCODE -ne 0) {
        "=== ΣΦΑΛΜΑ στο $name (exit $LASTEXITCODE), σταματάω ===" | Out-File $log -Append -Encoding utf8
        exit $LASTEXITCODE
    }
}

Invoke-Step "tune_lr" @("tune_lr.py")
Invoke-Step "train" @("train.py", "--model", "all")
Invoke-Step "compare" @("compare.py")
Invoke-Step "explain" @("explain.py")
"=== ΤΕΛΟΣ  $(Get-Date -Format 'yyyy-MM-dd HH:mm') ===" | Out-File $log -Append -Encoding utf8
