# 打包提交材料：复制最新评测报告并生成 学号姓名.zip
$root = "C:\Users\lvzy\Desktop\exercise_3"
$submit = Join-Path $root "24050932吕展颜"
$latest = Get-ChildItem (Join-Path $root "outputs\自测结果") -Directory | Sort-Object Name -Descending | Select-Object -First 1
if ($latest -and (Test-Path (Join-Path $latest.FullName "评测报告.txt"))) {
    Copy-Item (Join-Path $latest.FullName "评测报告.txt") $submit -Force
    Write-Host "评测报告.txt 已复制自: $($latest.Name)"
} else {
    Write-Host "警告：未找到评测报告"
}
Remove-Item -Recurse -Force (Join-Path $submit "__pycache__") -ErrorAction SilentlyContinue
Get-ChildItem $submit | ForEach-Object { Write-Host ("  {0}  {1:N0} B" -f $_.Name, $_.Length) }
Set-Location $root
Compress-Archive -Path $submit -DestinationPath (Join-Path $root "24050932吕展颜.zip") -Force
Write-Host ("zip 已生成: {0:N0} 字节" -f (Get-Item (Join-Path $root "24050932吕展颜.zip")).Length)
