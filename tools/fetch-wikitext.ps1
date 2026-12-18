$ErrorActionPreference = 'Stop'
$dir = Join-Path $PSScriptRoot '../models/wikitext'
$null = New-Item -ItemType Directory -Force -Path $dir
$base = 'https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1'
$hash = @{
    train = 'e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7'
    validation = '204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c'
    test = '5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91'
}
foreach ($name in $hash.Keys) {
    $path = Join-Path $dir "$name.parquet"
    if (!(Test-Path -LiteralPath $path)) {
        curl.exe --fail --location --retry 3 --silent --show-error "$base/$name-00000-of-00001.parquet" -o "$path.part"
        if ($LASTEXITCODE -or (Get-FileHash -LiteralPath "$path.part").Hash -ne $hash[$name]) { throw "Bad download $name" }
        Move-Item -LiteralPath "$path.part" -Destination $path
    }
    if ((Get-FileHash -LiteralPath $path).Hash -ne $hash[$name]) {throw "Hash mismatch in $path"}
    Write-Output "Verified $name"
}
