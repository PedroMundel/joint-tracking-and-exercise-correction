import json, random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# ─── Caminhos ─────────────────────────────────────────────────────────────────
BASE_DIR     = Path(__file__).parent
CONTENT_DIR  = BASE_DIR / "content"
PICKFRAMES   = CONTENT_DIR / "PICKFRAMES"
OUT_DIR      = BASE_DIR / "outputs"
PRED_JSON    = OUT_DIR / "relabelled_keypoints.json"

assert PRED_JSON.exists(), f"Arquivo {PRED_JSON} não encontrado. Rode o script anterior antes."

# ─── 1) Carrega predições e indexa pelo nome do arquivo ──────────────────────
with open(PRED_JSON, encoding="utf-8") as f:
    preds = json.load(f)   # preds agora é um dict: {file_name: {label: [x,y], ...}}

# só mantêm arquivos com alguma predição
pred_by_fname = {fname: meta for fname, meta in preds.items() if meta}

# ─── 2) Mapeia nome-arquivo → caminho completo; agrupa por pasta-vídeo ───────
all_paths = {p.name: p for p in PICKFRAMES.rglob("*.jpg")}

videos = {}
for fname, meta in pred_by_fname.items():
    path = all_paths.get(fname)
    if not path:
        continue
    vid = path.parent.name
    videos.setdefault(vid, []).append((path, meta))

# Garante pelo menos 5 frames por vídeo
videos = {v: lst for v, lst in videos.items() if len(lst) >= 5}
assert len(videos) >= 5, "Menos de 5 vídeos com 5+ frames preditos."

# ─── 3) Seleciona 5 vídeos e 5 frames de cada ───────────────────────────────
chosen_videos = random.sample(list(videos.keys()), 5)
samples = []
for vid in chosen_videos:
    frames = sorted(videos[vid], key=lambda x: x[0].name)
    step   = len(frames) // 5
    for i in range(5):
        samples.append(frames[i*step])

# ─── 4) Função de desenho (scatter simples) ─────────────────────────────────
def draw_meta(ax, meta):
    for label, (x, y) in meta.items():
        ax.scatter(x, y, s=20)
        ax.text(x+2, y-2, label, fontsize=6, color='yellow')

# ─── 5) Plot 5×10 ─────────────────────────────────────────────────────────────
batch = 0
for i in range(0, len(samples), 5):
    sub = samples[i : i + 5]

    fig, axes = plt.subplots(1, len(sub), figsize=(12, 3))
    if len(sub) == 1:
        axes = [axes]

    for ax, (path, meta) in zip(axes, sub):
        img = Image.open(path).convert("RGB")
        ax.imshow(img)
        draw_meta(ax, meta)
        ax.set_title(f"{path.parent.name}\n{path.name}", fontsize=7)
        ax.axis("off")

    plt.tight_layout()
    #fig.savefig(OUT_DIR / f"vis_batch_{batch:02d}.png", dpi=150)
    plt.show()
    #plt.close(fig)

    batch += 1
    if i + 5 < len(samples):
        input(f"[Lote {batch}] Pressione <Enter> para ver os próximos 5…")