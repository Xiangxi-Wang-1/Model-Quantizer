# Adds the newest GGUF made by Model Quantizer to LM Studio (hard link, so it uses no extra disk space).
$f = Get-ChildItem "$PSScriptRoot\quantized\job-*\*.gguf" | Where-Object Name -notlike '*.partial.gguf' |
  Sort-Object LastWriteTime -Descending | Select-Object -First 1
if (-not $f) { Write-Host 'No converted model found yet. Convert one in the app first.'; exit 1 }
$name = "quantized-$($f.BaseName)-$(Get-Date -Format 'MMdd-HHmm')"
Write-Host "Adding $($f.FullName) as $name"
& "$env:USERPROFILE\.lmstudio\bin\lms.exe" import --hard-link --user-repo "demo/$name" -y $f.FullName
exit $LASTEXITCODE
