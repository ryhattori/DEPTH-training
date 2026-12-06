$Root = "<root>"
"E: free GB " + [math]::Round((Get-PSDrive E).Free / 1GB)
"v7 cache GB " + [math]::Round((Get-ChildItem $Root\data\slide_series_v7 | Measure-Object Length -Sum).Sum / 1GB, 1)
if (Test-Path $Root\data\slide_series_v8) { "slide_series_v8 exists - stop"; exit 1 }
$Py = "$Root\envs\secreg\python.exe"
$Out = "$Root\data\slide_series_v8"
$tr = "$Py tools\train_slide_seg.py --cache $Out --out $Root\runs\slide_v8 --steps 50000 --batch 8 --crop 768 --workers 16 --val-every 2000 --n-val 40 --real $Root\data\real_slides --p-real 0.3 --p-touch 0.25 --p-pack-up 0.25 > $Root\logs\slide_v8.log 2>&1"
$cmd = "cmd /c set PYTHONUNBUFFERED=1&& cd /d $Root\code\repo&& $Py tools\make_slide_cache.py --preset v8 --size 960 --atlas $Root\data\atlas --out $Out --start 900000 --count 40 > $Root\logs\slidecache_v8_val.log 2>&1 && $Py tools\make_slide_cache.py --preset v8 --size 960 --atlas $Root\data\atlas --out $Out --start 0 --count 1600 > $Root\logs\slidecache_v8_train.log 2>&1 && $tr"
$res = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$cmd}
"started pid " + $res.ProcessId
