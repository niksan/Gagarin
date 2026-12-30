param([string]$SevenZip = "$env:ProgramFiles\7-Zip\7z.exe")
# Run inside an x64 Developer PowerShell for VS 2022 with CUDA Toolkit 13 on PATH.
$ErrorActionPreference = 'Stop'
foreach ($tool in 'cl.exe','link.exe','nvcc.exe','curl.exe',$SevenZip) { Get-Command $tool | Out-Null }
if (!(nvcc.exe --version | Select-String 'release 13\.')) { throw 'Expected CUDA 13.x' }
if (!$env:CUDA_PATH) {throw 'Set CUDA_PATH to the CUDA 13 toolkit'}
$env:LIB = "$env:CUDA_PATH\lib\x64;$env:LIB"
$build = Join-Path $PSScriptRoot 'build'
$run = Join-Path $build ([Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Force $run | Out-Null
function Get-VerifiedArchive($Url, $Name, $Sha256) {
  $archive = Join-Path $build $Name
  if (!(Test-Path -LiteralPath $archive)) {
    curl.exe --fail --location --retry 3 --output $archive $Url
    if ($LASTEXITCODE) {throw "Download failed: $Name"}
  }
  if ((Get-FileHash -LiteralPath $archive).Hash -ne $Sha256) {throw "Digest mismatch: $Name"}
}
Get-VerifiedArchive 'https://github.com/Niko1221/Strata/releases/download/v0.2.46/Strata-0.2.46-windows-x64-setup.exe' 'base46.exe' '2c4a6e9fd940d136a7cbddbd69d9186e36317e3d4f17fc128add8ed49a5e498a'
Get-VerifiedArchive 'https://github.com/tauri-apps/binary-releases/releases/download/nsis-3.11/nsis-3.11.zip' 'nsis.zip' 'c7d27f780ddb6cffb4730138cd1591e841f4b7edb155856901cdf5f214394fa1'
$stage = Join-Path $run 'base46'
& $SevenZip x "$build\nsis.zip" "-o$run" -y
if ($LASTEXITCODE) {throw 'NSIS extraction failed'}
& $SevenZip x "$build\base46.exe" "-o$stage" -y
if ($LASTEXITCODE) {throw 'Desktop extraction failed'}
$python = "$stage\control\python\python.exe"
& "$stage\node\node.exe" "$PSScriptRoot\test-order.mjs"
if ($LASTEXITCODE) {throw 'Muse chat ordering test failed'}
& $python -B "$PSScriptRoot\test_sm86.py"
if ($LASTEXITCODE) {throw 'Protocol or selection test failed'}
& $python -B "$PSScriptRoot\compile.py" "$run\cuda"
if ($LASTEXITCODE) {throw 'Runner build failed'}
& $python -B "$PSScriptRoot\stage.py" $stage "$run\cuda"
if ($LASTEXITCODE) {throw 'Staging failed'}
$out = Join-Path $build 'Strata-niksan-0.2.46.3-Muse-windows-x64-setup.exe'
& "$run\nsis-3.11\Bin\makensis.exe" /V3 /INPUTCHARSET UTF8 "/DSTAGE=$stage" "/DOUTPUT=$out" "$PSScriptRoot\setup.nsi"
if ($LASTEXITCODE) {throw 'NSIS build failed'}
Get-FileHash $out
