# 训练看门狗：train.log 超过 12 分钟无更新则判定挂起，杀进程并带 --resume 重启。
$dir = "C:\Users\lvzy\Desktop\exercise_3\24050932吕展颜"
$deadline = (Get-Date).AddHours(8)
while ((Get-Date) -lt $deadline) {
    Start-Sleep -Seconds 300
    $log = Join-Path $dir "train.log"
    if (-not (Test-Path $log)) { continue }
    $tail = Get-Content -Encoding UTF8 $log -Tail 3
    if ($tail -match "=== 训练完成 ===") { Write-Host "检测到训练完成，看门狗退出"; break }
    $mtime = (Get-Item $log).LastWriteTime
    if ($mtime -lt (Get-Date).AddMinutes(-12)) {
        Write-Host ("{0} 检测到训练挂起（日志无更新），重启训练" -f (Get-Date -Format 'HH:mm:ss'))
        Get-Process python -ErrorAction SilentlyContinue | Stop-Process -Force
        Start-Sleep -Seconds 8
        Start-Process -FilePath python -ArgumentList "train.py --resume --extra-data ../dev/extra_desk2.npz ../dev/extra_room.npz" -WorkingDirectory $dir -WindowStyle Hidden
    }
}
