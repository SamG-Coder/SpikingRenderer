# Pinned Qwen2.5-1.5B-Instruct. The teacher and recipient share tokenizer bytes.
$ErrorActionPreference = 'Stop'
$directory = Join-Path $PSScriptRoot '../models/qwen2.5-1.5b-instruct'
$null = New-Item -ItemType Directory -Force -Path $directory
$revision = '989aa7980e4cf806f80c7fef2b1adb7bc71aa306'
$base = "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/resolve/$revision"
$hash = [ordered]@{
    'config.json' = '98d2ff8cc47488d08a2b0b3acf4eb99ef210779b42bd48605f6b8e36acdbf670'
    'tokenizer.json' = 'c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539'
    'model.safetensors' = 'dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee'
}
foreach ($name in $hash.Keys) {
    $path = Join-Path $directory $name
    if (!(Test-Path -LiteralPath $path)) {
        curl.exe --fail --location --retry 3 --silent --show-error --output "$path.part" "$base/$name"
        if ($LASTEXITCODE -or (Get-FileHash -LiteralPath "$path.part").Hash -ne $hash[$name]) {
            throw "Bad download for $name"
        }
        Move-Item -LiteralPath "$path.part" -Destination $path
    }
    if ((Get-FileHash -LiteralPath $path).Hash -ne $hash[$name]) { throw "Unexpected contents in $path" }
    Write-Output "Verified $name"
}
