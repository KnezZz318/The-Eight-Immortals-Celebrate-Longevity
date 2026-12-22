import os
os.environ["HF_HOME"] = r"E:\~Video\八仙庆寿\_hf_cache"
os.environ["TEMP"] = r"E:\~Video\八仙庆寿\_uv_tmp"
from safetensors import safe_open
from huggingface_hub import hf_hub_download

p = r"E:\~Video\八仙庆寿\_hf_cache\hub\models--SG161222--Realistic_Vision_V5.1_noVAE\snapshots\1e9f017a7b1eaefb63a1900ea6c5953d2739fd21\unet\diffusion_pytorch_model.safetensors"
need = False
try:
    with safe_open(p, framework="pt") as f:
        print("UNET_ALREADY_OK keys=", len(f.keys()), flush=True)
except Exception as e:
    print("UNET_CORRUPT:", e, flush=True)
    need = True

if need:
    new_p = hf_hub_download("SG161222/Realistic_Vision_V5.1_noVAE", "unet/diffusion_pytorch_model.safetensors", force_download=True)
    with safe_open(new_p, framework="pt") as f:
        print("UNET_REPAIRED_OK keys=", len(f.keys()), "path=", new_p, flush=True)
