import os, json, math, threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import torch
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm                     #  ← barra de progresso
from torchvision.transforms import ToTensor
from torchvision.models.detection import keypointrcnn_resnet50_fpn
from pycocotools.coco import COCO

# ─── CONFIGURAÇÃO ─────────────────────────────────────────────────────────────
CONTENT   = Path(__file__).parent / "content"
DATA_DIR  = Path(__file__).parent / "data"
OUTPUT_DIR = Path(__file__).parent / "outputs"

PICKFRAMES_DIR = CONTENT / "PICKFRAMES"
TRAIN_JSON     = DATA_DIR / "coco_train.json"
VAL_JSON       = DATA_DIR / "coco_val.json"
MODEL_PATH     = DATA_DIR / "outputs" / "kp_rcnn_best.pth"
OUTPUT_JSON    = OUTPUT_DIR / "predicted_keypoints.json"
DIST_THRESH    = 30.0   # pixels

# ─── 1) CARREGA MODELO ─────────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = keypointrcnn_resnet50_fpn(pretrained=False, num_keypoints=17)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device).eval()

# Para usar o mesmo modelo em todos os threads sem conflitos, usamos um lock.
model_lock = threading.Lock()

# ─── 2) PREPARA GROUND-TRUTH COCO (327 imagens) ───────────────────────────────
gt  = COCO(TRAIN_JSON)
gt2 = COCO(VAL_JSON)
gt.dataset["images"]      += gt2.dataset["images"]
gt.dataset["annotations"] += gt2.dataset["annotations"]
gt.createIndex()
annotated_ids = {img["file_name"]: img["id"] for img in gt.dataset["images"]}

# ─── 3) LISTA TODAS AS FRAMES (~15k) ───────────────────────────────────────────
all_paths = list(Path(PICKFRAMES_DIR).rglob("*.jpg"))

# Contadores globais (usar ***listas*** ou dicts basicos, append é thread-safe)
counts_all       = {"none": 0, "predicted": 0}
counts_annotated = {"none": 0, "bad": 0, "good": 0}
distances        = []
results          = []

# locks para proteger escrita concorrente
cnt_lock   = threading.Lock()
dist_lock  = threading.Lock()
res_lock   = threading.Lock()

# ─── 4) FUNÇÃO QUE PROCESSA UMA ÚNICA IMAGEM ──────────────────────────────────
def process_frame(path: Path):
    file_name = path.name
    img_id    = annotated_ids.get(file_name, None)

    # carregamento & pré-processamento
    img   = Image.open(path).convert("RGB")
    img_t = ToTensor()(img).to(device)

    # inferência (exclusiva no modelo)
    with model_lock, torch.no_grad():
        out = model([img_t])[0]

    kps_pred = out["keypoints"].cpu().numpy()
    scores   = out["scores"].cpu().numpy()

    # Caso sem instâncias
    if len(kps_pred) == 0:
        with cnt_lock:
            counts_all["none"] += 1
            if img_id is not None:
                counts_annotated["none"] += 1
        res = {
            "image_id": img_id,
            "file_name": file_name,
            "predicted_keypoints": [],
            "score": None,
            "mean_distance": None
        }
        with res_lock:
            results.append(res)
        return

    # Ao menos uma predição
    with cnt_lock:
        counts_all["predicted"] += 1

    best = int(scores.argmax())
    kp   = kps_pred[best]          # (17,3)
    xy   = kp[:, :2]
    scr  = float(scores[best])

    mean_dist = None
    if img_id is not None:
        ann_ids = gt.getAnnIds(imgIds=img_id, iscrowd=False)
        gts     = gt.loadAnns(ann_ids)

        def avg_dist(gt_kp):
            arr  = torch.tensor(gt_kp, dtype=torch.float32).reshape(-1,3).numpy()
            vis  = arr[:, 2] > 0
            dists = [
                math.hypot(xy[i, 0] - arr[i, 0], xy[i, 1] - arr[i, 1])
                for i in range(arr.shape[0]) if vis[i]
            ]
            return sum(dists) / len(dists) if dists else float("inf")

        mean_dist = min(avg_dist(g["keypoints"]) for g in gts)
        with dist_lock:
            distances.append(mean_dist)
        with cnt_lock:
            if mean_dist <= DIST_THRESH:
                counts_annotated["good"] += 1
            else:
                counts_annotated["bad"]  += 1

    with res_lock:
        results.append({
            "image_id": img_id,
            "file_name": file_name,
            "predicted_keypoints": kp.reshape(-1).tolist(),
            "score": scr,
            "mean_distance": mean_dist
        })

# ─── 5) EXECUÇÃO EM PARALELO COM PROGRESS BAR ─────────────────────────────────
# Ajuste max_workers conforme CPU. A GPU é compartilhada pelo lock.
max_workers = os.cpu_count() - 2  # ou um valor menor
with ThreadPoolExecutor(max_workers=max_workers) as pool:
    # `as_completed` devolve futures conforme terminam; combinamos com tqdm
    futures = {pool.submit(process_frame, p): p for p in all_paths}
    for _ in tqdm(as_completed(futures), total=len(futures), desc="Processando"):
        pass   # a lógica acontece dentro de process_frame()

# ─── 6) RESUMO E PLOTS ─────────────────────────────────────────────────────────
total_all = len(all_paths)
total_ann = len(annotated_ids)

print(f"Total frames (inferidas): {total_all}")
print("Sem instâncias:", counts_all["none"])
print("Com instâncias:", counts_all["predicted"])
print(f"\nTotal anotadas: {total_ann}")
print("none:", counts_annotated["none"])
print("bad :", counts_annotated["bad"])
print("good:", counts_annotated["good"])

# 6.1 Histograma de distâncias (anotadas)
plt.figure(figsize=(6, 4))
plt.hist(distances, bins=20)
plt.title("Distâncias médias por frame (anotadas)")
plt.xlabel("Distância média (px)")
plt.ylabel("Número de frames")
plt.tight_layout()
plt.show()

# 6.2 Barra: none vs predicted (todas)
plt.figure(figsize=(4, 4))
plt.bar(["none", "predicted"], [counts_all["none"], counts_all["predicted"]])
plt.title("Predição em todo o dataset")
plt.ylabel("Número de frames")
plt.tight_layout()
plt.show()

# 6.3 Barra: none/bad/good (anotadas)
plt.figure(figsize=(4, 4))
plt.bar(["none", "bad", "good"],
        [counts_annotated["none"], counts_annotated["bad"], counts_annotated["good"]])
plt.title("Qualidade (apenas frames anotadas)")
plt.ylabel("Número de frames")
plt.tight_layout()
plt.show()

# ─── 7) EXPORTA JSON ───────────────────────────────────────────────────────────
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
with open(OUTPUT_JSON, "w") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(f"\nPredições e métricas salvos em {OUTPUT_JSON}")
