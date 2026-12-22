import onnxruntime as ort
for fn in ["det_10g.onnx", "w600k_r50.onnx", "1k3d68.onnx", "2d106det.onnx"]:
    p = rf"E:\~Video\八仙庆寿\_models_refbank\buffalo_l\{fn}"
    s = ort.InferenceSession(p, providers=["CPUExecutionProvider"])
    print(fn)
    print("  IN :", [(i.name, i.shape, i.type) for i in s.get_inputs()])
    print("  OUT:", [(o.name, o.shape, o.type) for o in s.get_outputs()])
