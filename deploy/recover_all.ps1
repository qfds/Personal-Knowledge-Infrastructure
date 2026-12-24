# KnowBase full-environment recovery (M2-0). Deterministic order:
# WSL services (dockerd + compose PG/Qdrant) -> wait ports -> API task -> wait health.
# Success is judged ONLY by /api/v1/health components, never by task exit codes.
$ErrorActionPreference = 'Continue'
$root = Split-Path $PSScriptRoot -Parent
$rootWsl = (wsl -d Ubuntu wslpath -a $root).Trim()
function Test-Port($p) { [bool](Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue) }
Write-Output "[recover] step1: WSL docker services"
wsl -u root sh $rootWsl/deploy/start_services.sh
for ($i=0; $i -lt 60; $i++) {
  if ((Test-Port 5432) -and (Test-Port 6333)) { break }
  Start-Sleep -Seconds 2
}
Write-Output "[recover] pg=$(Test-Port 5432) qdrant=$(Test-Port 6333)"
if (-not ((Test-Port 5432) -and (Test-Port 6333))) { Write-Output "[recover] FAIL: PG/Qdrant ports not listening"; exit 1 }
Write-Output "[recover] step2: API scheduled task"
if (-not (Test-Port 8000)) { Start-ScheduledTask -TaskName KnowBaseApiStart }
for ($i=0; $i -lt 40; $i++) {
  Start-Sleep -Seconds 3
  try {
    $h = Invoke-RestMethod -Uri 'http://127.0.0.1:8000/api/v1/health' -TimeoutSec 5
    if ($h.healthy) {
      $ui = 0
      try { $ui = (Invoke-WebRequest -Uri 'http://127.0.0.1:8000/' -TimeoutSec 5 -UseBasicParsing).StatusCode } catch { $ui = -1 }
      Write-Output "[recover] OK healthy=true docs=$($h.doc_count) points=$($h.qdrant_count) version=$($h.active_index_version) ui8000=$ui"; exit 0 }
    Write-Output "[recover] waiting: components=$($h.components | ConvertTo-Json -Compress)"
  } catch { Write-Output "[recover] waiting health: $($_.Exception.Message)" }
}
Write-Output "[recover] FAIL: health not green in time"; exit 1
