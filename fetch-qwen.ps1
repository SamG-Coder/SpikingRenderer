$ErrorActionPreference = 'Stop'
$revision = '7ae557604adf67be50417f59c2c2f167def9a775'
$expected = 'fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe'
$directory = Join-Path $PSScriptRoot 'models'
$null = New-Item -ItemType Directory -Force -Path $directory
$path = Join-Path $directory 'qwen2.5-0.5b-instruct.safetensors'
if (!(Test-Path -LiteralPath $path)) {
    $url = "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/$revision/model.safetensors"
    curl.exe --fail --location --retry 3 --silent --show-error --output "$path.part" $url
    if ($LASTEXITCODE -ne 0) { throw 'Download failed' }
    if ((Get-FileHash -LiteralPath "$path.part").Hash -ne $expected) { throw 'Download SHA-256 mismatch' }
    Move-Item -LiteralPath "$path.part" -Destination $path
} elseif ((Get-FileHash -LiteralPath $path).Hash -ne $expected) {
    throw "Existing file has a different SHA-256. Leaving $path untouched."
}
Write-Output "Verified $path"

# The independent evaluation runs the original and recovered models on the
# same tokenizer and architecture. No remote Python code is used.
$assets = @{
    'config.json' = '18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45'
    'tokenizer.json' = 'c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539'
}
foreach ($name in $assets.Keys) {
    $asset = Join-Path $directory $name
    if (!(Test-Path -LiteralPath $asset)) {
        $url = "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/$revision/$name"
        curl.exe --fail --location --retry 3 --silent --show-error --output "$asset.part" $url
        if ($LASTEXITCODE -or (Get-FileHash -LiteralPath "$asset.part").Hash -ne $assets[$name]) {
            throw "Download or verification failed for $name"
        }
        Move-Item -LiteralPath "$asset.part" -Destination $asset
    }
    if ((Get-FileHash -LiteralPath $asset).Hash -ne $assets[$name]) { throw "Unexpected contents in $asset" }
    Write-Output "Verified $asset"
}
