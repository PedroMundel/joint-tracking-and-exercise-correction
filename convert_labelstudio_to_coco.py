"""
Converte anotações do Label Studio para o formato COCO.
"""

import json
from pathlib import Path
from collections import defaultdict
import numpy as np
from PIL import Image

# Constantes
current_dir = Path(__file__).parent.resolve()
BASE_DIR = current_dir / "content" / "PICKFRAMES_TRAIN_SET" / "Elevacao_lateral"
OUTPUT_JSON = BASE_DIR / "coco_annotations_merged.json"

COCO_KEYPOINTS = [
    "Nose", "Left Eye", "Right Eye", "Left Ear", "Right Ear",
    "Left Shoulder", "Right Shoulder", "Left Elbow", "Right Elbow",
    "Left Wrist", "Right Wrist", "Left Hip", "Right Hip",
    "Left Knee", "Right Knee", "Left Ankle", "Right Ankle"
]

COCO_SKELETON = [
    [17, 15], [15, 13], [16, 14], [14, 12], [13, 7],
    [12, 6], [7, 6], [7, 9], [9, 11], [6, 8],
    [8, 10], [7, 1], [6, 1], [1, 3], [3, 5],
    [1, 2], [2, 4]
]

VIS_1 = "Visibility 1 (occluded)"
VIS_0 = "Visibility 0 (not labeled)"
VIS_THRESHOLD = 25  # px

def dist(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))

def convert_tudo(base_dir: Path, out_path: Path):
    images = []
    annos = []
    img_id = 0
    ann_id = 0

    for pasta in base_dir.iterdir():
        if not pasta.is_dir():
            continue

        jsons = list(pasta.glob("*.json"))
        if not jsons:
            continue

        with open(jsons[0], encoding="utf-8") as f:
            data = json.load(f)

        for item in data:
            name_raw = Path(item["data"]["image"]).name
            name_img = name_raw.split("-", 1)[1] if "-" in name_raw else name_raw
            img_path = pasta / name_img
            if not img_path.exists():
                continue

            # renomeia se não tiver prefixo
            pref = f"{pasta.name}_"
            if not name_img.startswith(pref):
                novo = pref + name_img
                img_path.rename(img_path.with_name(novo))
                img_path = img_path.with_name(novo)
                name_img = novo

            # pega tamanho
            with Image.open(img_path) as img:
                w, h = img.size

            # keypoints + bbox
            results = item["annotations"][0]["result"]
            raw_kps = defaultdict(list)
            vis0 = []
            vis1 = []
            bbox = None

            for r in results:
                if r["type"] == "keypointlabels":
                    lbl = r["value"]["keypointlabels"][0]
                    x = r["value"]["x"] * w / 100
                    y = r["value"]["y"] * h / 100
                    if lbl == VIS_0:
                        vis0.append((x, y))
                    elif lbl == VIS_1:
                        vis1.append((x, y))
                    else:
                        raw_kps[lbl] = [x, y]
                elif r["type"] == "rectanglelabels":
                    x = r["value"]["x"] * w / 100
                    y = r["value"]["y"] * h / 100
                    bw = r["value"]["width"] * w / 100
                    bh = r["value"]["height"] * h / 100
                    bbox = [x, y, bw, bh]

            final_kps = []
            num_kp = 0
            for nome in COCO_KEYPOINTS:
                if nome in raw_kps:
                    x, y = raw_kps[nome]
                    v = 2
                    if any(dist((x, y), p) < VIS_THRESHOLD for p in vis1):
                        v = 1
                    elif any(dist((x, y), p) < VIS_THRESHOLD for p in vis0):
                        v = 0
                    if v != 0:
                        num_kp += 1
                    final_kps += [x, y, v]
                else:
                    final_kps += [0, 0, 0]

            images.append({
                "id": img_id,
                "file_name": name_img,
                "width": w,
                "height": h
            })
            annos.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": 1,
                "bbox": bbox or [0, 0, 0, 0],
                "keypoints": final_kps,
                "num_keypoints": num_kp,
                "iscrowd": 0,
                "area": (bbox[2] * bbox[3]) if bbox else 0
            })

            img_id += 1
            ann_id += 1

    coco = {
        "images": images,
        "annotations": annos,
        "categories": [{
            "id": 1,
            "name": "person",
            "supercategory": "person",
            "keypoints": COCO_KEYPOINTS,
            "skeleton": COCO_SKELETON
        }]
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(coco, f, indent=2)

    print(f"Anotações COCO mescladas salvas em: {out_path}")

if __name__ == "__main__":
    convert_tudo(BASE_DIR, OUTPUT_JSON)
