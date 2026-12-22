$ErrorActionPreference = "Continue"
$env:HF_HOME = "E:\~Video\八仙庆寿\_hf_cache"
$env:TEMP = "E:\~Video\八仙庆寿\_uv_tmp"
$env:TMP = "E:\~Video\八仙庆寿\_uv_tmp"
$env:PYTHONIOENCODING = "utf-8"

$py = "E:\~Video\八仙庆寿\_zerg_venv\Scripts\python.exe"
$root = "E:\~Video\八仙庆寿\Gemini_校勘与画面\画面_Zerg竞赛"
$log = Join-Path $root "offline_gpu_queue.log"

"=== OFFLINE GPU QUEUE START: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ===" | Out-File -FilePath $log -Encoding utf8

"[PRE-CHECK] Verifying & repairing Realistic_Vision_V5.1 UNet integrity before going offline..." | Tee-Object -FilePath $log -Append
& $py -u -c "
import os
os.environ['HF_HOME'] = r'E:\~Video\八仙庆寿\_hf_cache'
from safetensors import safe_open
from huggingface_hub import hf_hub_download
p = r'E:\~Video\八仙庆寿\_hf_cache\hub\models--SG161222--Realistic_Vision_V5.1_noVAE\snapshots\1e9f017a7b1eaefb63a1900ea6c5953d2739fd21\unet\diffusion_pytorch_model.safetensors'
need = False
try:
    with safe_open(p, framework='pt') as f:
        print('UNET OK! keys=', len(f.keys()), flush=True)
except Exception as e:
    print('UNET CORRUPT/TRUNCATED:', e, '-> Re-downloading cleanly...', flush=True)
    need = True
if need:
    new_p = hf_hub_download('SG161222/Realistic_Vision_V5.1_noVAE', 'unet/diffusion_pytorch_model.safetensors', force_download=True)
    with safe_open(new_p, framework='pt') as f:
        print('UNET REPAIRED & VERIFIED! keys=', len(f.keys()), flush=True)
" 2>&1 | Tee-Object -FilePath $log -Append

# Now lock 100% OFFLINE for all 3 heavy GPU/Ref pipelines!
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"

"[STEP 0/3] Ingesting user's 4 historical photos + 1989 BV13v4y1Z7o9 rehearsal video via ArcFace..." | Tee-Object -FilePath $log -Append
& $py -u "$root\_performer_refs\step2b_ingest_user_treasures.py" 2>&1 | Tee-Object -FilePath $log -Append
"=== STEP 0 EXIT=$LASTEXITCODE ($(Get-Date -Format 'HH:mm:ss')) ===" | Tee-Object -FilePath $log -Append

"[STEP 1/3] Running PiSA-SR V2 Polish + Robe Delineation + CinemaOpticsV6GPU + 5s Clip..." | Tee-Object -FilePath $log -Append
& $py -u "$root\team6_pisasr_diff\run_pisasr_v2_polish.py" 2>&1 | Tee-Object -FilePath $log -Append
"=== STEP 1 EXIT=$LASTEXITCODE ($(Get-Date -Format 'HH:mm:ss')) ===" | Tee-Object -FilePath $log -Append

"[STEP 2/3] Running Transformer Cross-Attention IP-Adapter-FaceID-PlusV2 + ControlNet-Tile (All 12 Wide + Medium)..." | Tee-Object -FilePath $log -Append
& $py -u "$root\_performer_refs\step3_transformer_faceid_restore.py" 2>&1 | Tee-Object -FilePath $log -Append
"=== STEP 2 EXIT=$LASTEXITCODE ($(Get-Date -Format 'HH:mm:ss')) ===" | Tee-Object -FilePath $log -Append

"DONE $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" | Out-File -FilePath (Join-Path $root "OFFLINE_QUEUE_DONE.txt") -Encoding utf8
"=== OFFLINE GPU QUEUE COMPLETE: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ===" | Tee-Object -FilePath $log -Append
