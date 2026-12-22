import torch
ck = torch.load(r"E:\~Video\八仙庆寿\_models_refbank\ip_adapter_faceid\ip-adapter-faceid_sd15.bin", map_location="cpu", weights_only=False)
ip = ck["ip_adapter"]
print("TOTAL IP KEYS:", len(ip))
for k in list(ip.keys())[:24]:
    print(f"  {k}: {tuple(ip[k].shape)}")
print("LAST 6:")
for k in list(ip.keys())[-6:]:
    print(f"  {k}: {tuple(ip[k].shape)}")
