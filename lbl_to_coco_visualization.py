import json
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
from collections import defaultdict

current_dir = Path(__file__).parent.resolve()
BASE_DIR = current_dir / "content" / "PICKFRAMES_TRAIN_SET" / "Elevacao_lateral"
OUTPUT_JSON = BASE_DIR / "coco_annotations_merged.json"

with open(OUTPUT_JSON, "r", encoding="utf-8") as f:
    coco_data = json.load(f)

# agrupa por image_id
ann_by_image = defaultdict(list)
for ann in coco_data["annotations"]:
    ann_by_image[ann["image_id"]].append(ann)

skeleton = coco_data["categories"][0]["skeleton"]

target_folder = "ElevacaoLateral_1_c26"

# seleciona imagens que começam com o nome da pasta alvo
selected_images = [
    img_meta
    for img_meta in coco_data["images"]
    if img_meta["file_name"].startswith(f"{target_folder}__")
]

for img_meta in selected_images:
    img_id = img_meta["id"]
    img_name = img_meta["file_name"]
    folder, file = img_name.split("__", 1)
    img_path = BASE_DIR / folder / file
    if not img_path.exists():
        continue

    img = cv2.imread(str(img_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # desenha anotações
    for ann in ann_by_image[img_id]:
        kps = ann["keypoints"]
        pts = [(int(kps[i]), int(kps[i+1]), kps[i+2]) for i in range(0, len(kps), 3)]

        # deseha keypoints
        for x, y, v in pts:
            if v > 0:
                color = (0,255,0) if v == 2 else (0,255,255)
                cv2.circle(img, (x, y), 3, color, -1)

        # desenha linhas esqueleto
        for i1, i2 in skeleton:
            x1, y1, v1 = pts[i1-1]
            x2, y2, v2 = pts[i2-1]
            if v1 > 0 and v2 > 0:
                cv2.line(img, (x1, y1), (x2, y2), (255, 0, 0), 1)

        # bounding box
        x, y, w, h = map(int, ann["bbox"])
        cv2.rectangle(img, (x, y), (x + w, y + h), (255, 165, 0), 1)

    plt.figure(figsize=(6, 6))
    plt.imshow(img)
    plt.title(img_name)
    plt.axis("off")
    plt.show()
