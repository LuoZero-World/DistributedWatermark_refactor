param(
    [Parameter(Mandatory = $false)]
    [ValidateSet("fmnist", "cifar10", "cifar100")]
    [string]$Dataset = "fmnist"
)

# 总是从项目根目录启动，避免相对路径随当前终端目录变化。
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$ConfigPath = Join-Path $ProjectRoot "configs\$Dataset.yaml"
Set-Location $ProjectRoot

python -m distributed_watermark pipeline --config $ConfigPath
if ($LASTEXITCODE -ne 0) {
    throw "流水线执行失败，退出码：$LASTEXITCODE"
}

