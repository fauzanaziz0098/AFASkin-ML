# Menjaga HP (lewat USB) tetap bisa mengakses backend di laptop: http://127.0.0.1:8000 di HP -> port 8000 laptop.
# MIUI/kabel USB kadang memutus-sambung ADB, dan setiap kali itu terjadi pengalihan port hilang.
# Script ini memasangnya ulang setiap 2 detik. Hentikan dengan Ctrl+C.
#   powershell -ExecutionPolicy Bypass -File .\scripts\adb_reverse_watch.ps1
$port = 8000
$was = $true
while ($true) {
    $state = (& adb get-state 2>$null)
    if ($state -eq "device") {
        $list = (& adb reverse --list 2>$null) -join " "
        if ($list -notmatch "tcp:$port") {
            & adb reverse "tcp:$port" "tcp:$port" | Out-Null
            Write-Host ("[{0}] HP tersambung, adb reverse tcp:{1} dipasang ulang" -f (Get-Date -Format HH:mm:ss), $port)
        }
        $was = $true
    } elseif ($was) {
        Write-Host ("[{0}] HP tidak terdeteksi lewat USB, menunggu..." -f (Get-Date -Format HH:mm:ss))
        $was = $false
    }
    Start-Sleep -Seconds 2
}
