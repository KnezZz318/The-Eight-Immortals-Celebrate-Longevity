import os
os.environ["HF_HOME"] = r"E:\~Video\八仙庆寿\_hf_cache"
from huggingface_hub import hf_hub_download, snapshot_download

print("1) Downloading IP-Adapter-FaceID-PlusV2 weights...")
p1 = hf_hub_download("h94/IP-Adapter-FaceID", "ip-adapter-faceid-plusv2_sd15.bin")
p2 = hf_hub_download("h94/IP-Adapter-FaceID", "ip-adapter-faceid-plusv2_sd15_lora.safetensors")
print("  OK:", p1, p2)

print("2) Downloading ControlNet-Tile SD1.5 fp16...")
p3 = snapshot_download("lllyasviel/control_v11f1e_sd15_tile", allow_patterns=["config.json", "*.fp16.safetensors", "diffusion_pytorch_model.safetensors"])
print("  OK:", p3)

print("3) Downloading Realistic_Vision_V5.1_noVAE (fp16)...")
p4 = snapshot_download(
    "SG161222/Realistic_Vision_V5.1_noVAE",
    allow_patterns=["model_index.json", "scheduler/*", "tokenizer/*", "text_encoder/config.json", "text_encoder/model.fp16.safetensors", "unet/config.json", "unet/diffusion_pytorch_model.fp16.safetensors", "vae/config.json", "vae/diffusion_pytorch_model.fp16.safetensors"]
)
print("  OK:", p4)

print("4) Downloading CLIP-ViT-H-14 image encoder for IP-Adapter-FaceID-PlusV2...")
p5 = snapshot_download("h94/IP-Adapter", allow_patterns=["models/image_encoder/config.json", "models/image_encoder/model.safetensors"])
print("  OK:", p5)
print("ALL_TRANSFORMER_WEIGHTS_READY")
