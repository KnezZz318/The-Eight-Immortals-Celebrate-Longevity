import os, glob
from PIL import Image, ImageDraw, ImageFont

base = r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面_Zerg竞赛\_performer_refs\self_1987_frames"
out_path = r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面_Zerg竞赛\_performer_refs\sheet_1987_credits_and_solos.png"

dirs = sorted(os.listdir(base))
W, H = 240, 180
cols = 6
rows = len(dirs)
canvas = Image.new("RGB", (cols * W, rows * H), (20, 20, 20))
draw = ImageDraw.Draw(canvas)
try:
    font = ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc", 15)
except Exception:
    font = ImageFont.load_default()

for r, d in enumerate(dirs):
    imgs = sorted(glob.glob(os.path.join(base, d, "*.png")))
    picks = imgs[:6]
    for c, p in enumerate(picks):
        im = Image.open(p).convert("RGB").resize((W, H), Image.Resampling.LANCZOS)
        canvas.paste(im, (c * W, r * H))
        lbl = f"{d} | {os.path.basename(p)}"
        draw.rectangle([c*W, r*H, c*W+W, r*H+22], fill=(0, 0, 0))
        draw.text((c*W+4, r*H+2), lbl, fill=(255, 230, 100), font=font)

canvas.save(out_path)
print("SAVED:", out_path, canvas.size)
