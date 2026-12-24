# KnowBase daily backup (spec v3 S1-15, R18). Runs ON dell via schtasks.
# Strict order: (1) determine backup set, (2) pg_dump + verify, (3) one
# Qdrant snapshot per collection in the set + verify, (4) write manifest,
# (5) ONLY then delete files older than retention. Any failure -> delete
# nothing, log clearly, exit non-zero, no "passed" manifest.
# Passwords are read from deploy/.env inside this script only and are
# never printed or logged. Reference for the psql/pg_dump invocation
# pattern: knowbase-stage0-pg-backup.ps1 (stage 0).
param(
    [string]$BackupDir = 'D:\KnowBaseBackups',
    [int]$RetentionDays = 7,
    [string]$QdrantUrl = 'http://127.0.0.1:6333',
    [string]$PgBin = 'C:\Program Files\PostgreSQL\bin',
    [string]$EnvFile = ''
)

$ErrorActionPreference = 'Stop'
$DateStamp = (Get-Date).ToString('yyyyMMdd')
$LogPrefix = '[backup_daily]'

function Write-Log($msg) {
    $ts = (Get-Date).ToString('yyyy-MM-dd HH:mm:ss')
    Write-Output "$ts $LogPrefix $msg"
}

function Fail($msg) {
    Write-Log "FAIL: $msg"
    Write-Log 'FAIL: no old files were deleted; no passed manifest was written.'
    exit 1
}

# --- Resolve .env (password source; never printed) ---
if (-not $EnvFile) {
    $EnvFile = Join-Path $PSScriptRoot '.env'
    if (-not (Test-Path $EnvFile)) {
        $EnvFile = '%KB_HOME%\deploy\.env'
    }
}
if (-not (Test-Path $EnvFile)) { Fail "deploy/.env not found at $EnvFile" }
$envMap = @{}
Get-Content $EnvFile | ForEach-Object {
    if ($_ -match '^\s*([^#=][^=]*)=(.*)$') {
        $envMap[$Matches[1].Trim()] = $Matches[2].Trim()
    }
}
if (-not $envMap.ContainsKey('PG_PASSWORD')) { Fail 'PG_PASSWORD key not found in deploy/.env' }
$env:PGPASSWORD = $envMap['PG_PASSWORD']
$PgUser = if ($envMap.ContainsKey('PGUSER')) { $envMap['PGUSER'] } else { 'knowbase' }
$PgDb = if ($envMap.ContainsKey('PGDATABASE')) { $envMap['PGDATABASE'] } else { 'knowbase' }
$PgHost = if ($envMap.ContainsKey('PGHOST')) { $envMap['PGHOST'] } else { '127.0.0.1' }

if (-not (Test-Path $BackupDir)) { New-Item -ItemType Directory -Path $BackupDir | Out-Null }
Write-Log "START date=$DateStamp backup_dir=$BackupDir retention_days=$RetentionDays"

function Invoke-Psql($sql) {
    $out = & "$PgBin\psql.exe" -h $PgHost -U $PgUser -d $PgDb -At -F '|' -c $sql 2>&1
    if ($LASTEXITCODE -ne 0) { Fail "psql failed: $out" }
    return $out
}

# --- (1) Determine the backup set from index_state / index_generations ---
# Backup set = active version's collection + every retired-but-not-cleaned
# version's collection. The v3 schema has no separate "cleaned" marker:
# a version whose row is deleted from index_generations (cleanup step)
# drops out of the set; a retired row is treated as retained.
Write-Log 'STEP 1: determine backup set'
$activeVersion = (Invoke-Psql 'SELECT active_index_version FROM index_state WHERE id=1;') | Select-Object -First 1
if (-not $activeVersion) { Fail 'index_state has no row (id=1); cannot determine active version' }
$activeVersion = $activeVersion.Trim()
$genVersions = Invoke-Psql "SELECT version FROM index_generations WHERE status IN ('active','retired') ORDER BY version;"
$versions = @()
foreach ($v in $genVersions) { $v = $v.Trim(); if ($v) { $versions += $v } }
if ($activeVersion -notin $versions) { $versions += $activeVersion }
$collections = @()
foreach ($v in $versions) { $collections += "pki_chunks_bge_m3_$v" }
Write-Log "STEP 1 OK: active_version=$activeVersion collections=$($collections -join ',')"

# Active-ingest warning (checked now and again before the manifest).
function Get-ActiveJobCount {
    $n = Invoke-Psql "SELECT count(*) FROM ingestion_jobs WHERE status IN ('running','queued');"
    return [int]($n | Select-Object -First 1)
}
$jobsAtStart = Get-ActiveJobCount
if ($jobsAtStart -gt 0) {
    Write-Log "WARNING: $jobsAtStart ingestion job(s) running/queued at backup start; manifest will record this."
}

# --- (2) pg_dump + verification ---
Write-Log 'STEP 2: pg_dump'
$dumpFile = Join-Path $BackupDir "pg-$DateStamp.dump"
$dumpTime = (Get-Date).ToString('o')
& "$PgBin\pg_dump.exe" -h $PgHost -U $PgUser -d $PgDb -F c -f $dumpFile
if ($LASTEXITCODE -ne 0) { Fail "pg_dump exit=$LASTEXITCODE" }
$dumpItem = Get-Item $dumpFile -ErrorAction SilentlyContinue
if (-not $dumpItem -or $dumpItem.Length -le 0) { Fail 'pg_dump produced an empty or missing file' }
& "$PgBin\pg_restore.exe" -l $dumpFile | Out-Null
if ($LASTEXITCODE -ne 0) { Fail 'pg_restore -l (TOC check) failed on the new dump' }
$dumpSha = (Get-FileHash $dumpFile -Algorithm SHA256).Hash.ToLower()
Write-Log "STEP 2 OK: dump=$dumpFile bytes=$($dumpItem.Length) sha256=$dumpSha"

# --- (3) One Qdrant snapshot per collection in the set ---
Write-Log 'STEP 3: Qdrant snapshots'
$snapshots = @()
foreach ($coll in $collections) {
    Write-Log "STEP 3: snapshot collection=$coll"
    try {
        $created = Invoke-RestMethod -Method Post -Uri "$QdrantUrl/collections/$coll/snapshots" -Body '{}' -ContentType 'application/json' -TimeoutSec 600
    } catch {
        Fail "snapshot create failed for $coll : $($_.Exception.Message)"
    }
    $snapName = $created.result.name
    if (-not $snapName) { Fail "snapshot create for $coll returned no name" }
    try {
        $listed = Invoke-RestMethod -Method Get -Uri "$QdrantUrl/collections/$coll/snapshots" -TimeoutSec 60
    } catch {
        Fail "snapshot list failed for $coll : $($_.Exception.Message)"
    }
    $entry = @($listed.result) | Where-Object { $_.name -eq $snapName } | Select-Object -First 1
    if (-not $entry) { Fail "snapshot $snapName not found in list for $coll" }
    if (-not $entry.size -or -not $entry.checksum) {
        Fail "snapshot $snapName for $coll has no server size/checksum to verify against"
    }
    $snapFile = Join-Path $BackupDir "qdrant-$coll-$DateStamp.snapshot"
    $snapTime = (Get-Date).ToString('o')
    try {
        Invoke-WebRequest -Uri "$QdrantUrl/collections/$coll/snapshots/$snapName" -OutFile $snapFile -TimeoutSec 600
    } catch {
        Fail "snapshot download failed for $coll/$snapName : $($_.Exception.Message)"
    }
    $snapItem = Get-Item $snapFile -ErrorAction SilentlyContinue
    if (-not $snapItem -or $snapItem.Length -ne [long]$entry.size) {
        Fail "snapshot $snapName size mismatch: downloaded=$($snapItem.Length) server=$($entry.size)"
    }
    $snapSha = (Get-FileHash $snapFile -Algorithm SHA256).Hash.ToLower()
    if ($snapSha -ne ([string]$entry.checksum).ToLower()) {
        Fail "snapshot $snapName SHA256 mismatch: downloaded=$snapSha server=$($entry.checksum)"
    }
    $snapshots += [ordered]@{
        collection = $coll; file = (Split-Path $snapFile -Leaf); snapshot_name = $snapName
        size = $snapItem.Length; sha256 = $snapSha; time = $snapTime
    }
    Write-Log "STEP 3 OK: $coll snapshot=$snapName bytes=$($snapItem.Length) sha256=$snapSha"
}

# --- (4) Manifest ---
Write-Log 'STEP 4: write manifest'
$jobsAtEnd = Get-ActiveJobCount
$warnings = @()
if (($jobsAtStart -gt 0) -or ($jobsAtEnd -gt 0)) {
    $warnings += "ingestion_jobs running/queued during backup window (start=$jobsAtStart end=$jobsAtEnd); cross-store consistency must be verified by the §3.10 reconciliation on restore"
}
$manifest = [ordered]@{
    backup_date = $DateStamp
    active_version = $activeVersion
    collections = $collections
    pg_dump = [ordered]@{ file = (Split-Path $dumpFile -Leaf); sha256 = $dumpSha; time = $dumpTime }
    snapshots = $snapshots
    warnings = $warnings
}
$manifestFile = Join-Path $BackupDir "backup-manifest-$DateStamp.json"
$manifest | ConvertTo-Json -Depth 5 | Set-Content -Path $manifestFile -Encoding UTF8
Write-Log "STEP 4 OK: manifest=$manifestFile"

# --- (5) Cleanup: only after 2-4 passed. Strict patterns only. ---
Write-Log 'STEP 5: cleanup files older than retention'
$cutoff = (Get-Date).AddDays(-$RetentionDays)
# Keep at least one newest complete good backup set even if older than
# 7 days: the newest manifest whose listed files all exist on disk.
$keepFiles = @()
$manifests = Get-ChildItem $BackupDir -File -Filter 'backup-manifest-*.json' | Sort-Object Name -Descending
foreach ($m in $manifests) {
    try { $mj = Get-Content $m.FullName -Raw | ConvertFrom-Json } catch { continue }
    $need = @($mj.pg_dump.file) + @($mj.snapshots | ForEach-Object { $_.file }) + @($m.Name)
    $allExist = $true
    foreach ($f in $need) { if (-not (Test-Path (Join-Path $BackupDir $f))) { $allExist = $false } }
    if ($allExist) { $keepFiles = $need; break }
}
if ($keepFiles.Count -eq 0) {
    Write-Log 'STEP 5: no complete good backup set found; deleting nothing.'
} else {
    Write-Log "STEP 5: keeping newest complete good set: $($keepFiles -join ',')"
}
$deleted = @()
$patterns = @(
    @{ re = '^pg-\d{8}\.dump$'; kind = 'pg dump' },
    @{ re = '^qdrant-.+-\d{8}\.snapshot$'; kind = 'qdrant snapshot' },
    @{ re = '^backup-manifest-\d{8}\.json$'; kind = 'manifest' }
)
foreach ($f in (Get-ChildItem $BackupDir -File)) {
    $matched = $false
    foreach ($p in $patterns) { if ($f.Name -match $p.re) { $matched = $true } }
    if (-not $matched) { continue }  # non-matching filenames are never deleted
    if ($f.Name -in $keepFiles) { continue }
    if ($f.LastWriteTime -lt $cutoff) {
        Remove-Item $f.FullName -Force
        $deleted += $f.Name
        Write-Log "STEP 5: deleted $($f.Name)"
    }
}
Write-Log "DONE: backup set complete. deleted $($deleted.Count) old file(s)."
exit 0
