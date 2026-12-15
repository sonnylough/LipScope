param([string]$PythonArchive = '')
$ErrorActionPreference = 'Stop'
$dest = Join-Path $PSScriptRoot ('dist\' + [guid]::NewGuid().ToString('N').Substring(0,8))
$folder = Join-Path $dest 'LipScope'
New-Item -ItemType Directory -Path $folder -Force | Out-Null
if (!$PythonArchive) {
    $PythonArchive = Join-Path $dest 'python-embed.zip'
    Invoke-WebRequest -Uri 'https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip' -OutFile $PythonArchive -UseBasicParsing
}
if ((Get-FileHash -LiteralPath $PythonArchive).Hash -ne '4ACBED6DD1C744B0376E3B1CF57CE906F9DC9E95E68824584C8099A63025A3C3') {
    throw 'The embedded Python download did not match the expected digest.'
}
$python = Join-Path $folder 'python'
Expand-Archive -LiteralPath $PythonArchive -DestinationPath $python
Set-Content -LiteralPath (Join-Path $python 'python312._pth') -Encoding ascii -Value @('python312.zip','.','..\app','..\runtime')
$include = @(
    'Quick start.txt','app\components.json','app\server.py','app\reader.py','app\beam.py','app\expert.py','app\tracking.py','app\setup.py',
    'app\behavior.py','app\face_motion.py','app\body_motion.py',
    'app\review.py','app\word_evidence.py','web\evidence.js',
    'web\app.css','web\app.js','web\behavior.js','web\icons.svg','web\index.html','web\logo.svg','web\lucide-license.txt'
)
foreach ($file in $include) {
    $out = Join-Path $folder $file
    New-Item -ItemType Directory -Force -Path (Split-Path $out) | Out-Null
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot $file) -Destination $out
}
$compiler = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
$icon = Join-Path $PSScriptRoot 'app\LipScope.ico'
$exe = Join-Path $folder 'LipScope.exe'
& $compiler /nologo /optimize+ /target:winexe /platform:x64 /reference:System.Windows.Forms.dll /reference:System.Drawing.dll "/win32icon:$icon" "/out:$exe" (Join-Path $PSScriptRoot 'app\Launcher.cs')
if ($LASTEXITCODE -ne 0) { throw 'The launcher failed to compile.' }
Add-Type -AssemblyName System.IO.Compression.FileSystem
$zip = Join-Path $dest 'LipScope-Windows-x64.zip'
[IO.Compression.ZipFile]::CreateFromDirectory($folder, $zip, [IO.Compression.CompressionLevel]::Optimal, $true)
Get-FileHash -LiteralPath $zip | Format-List Hash,Path

