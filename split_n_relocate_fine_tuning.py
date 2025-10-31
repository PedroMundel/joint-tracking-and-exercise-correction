"""
Separa os dados do COCO em conjuntos de treino e validação, copiando as imagens
para os diretórios apropriados e gerando os arquivos JSON correspondentes.
"""

import json
import shutil
import random
from pathlib import Path
from collections import defaultdict


current_dir = Path(__file__).parent.resolve()
BASE_DIR     = current_dir / "content" / "PICKFRAMES_TRAIN_SET" / "Elevacao_lateral"
MERGED_JSON  = BASE_DIR / "coco_annotations_merged.json"
TRAIN_DIR    = BASE_DIR / "train2017"
VAL_DIR      = BASE_DIR / "val2017"
TRAIN_JSON   = BASE_DIR / "coco_train.json"
VAL_JSON     = BASE_DIR / "coco_val.json"
SPLIT_RATIO  = 0.8

# LOAD COCO JSON
with open(MERGED_JSON, "r", encoding="utf-8") as f:
    coco = json.load(f)

images      = coco["images"]
annotations = coco["annotations"]

# SHUFFLE & SPLIT
random.seed(42)
random.shuffle(images)
split_idx = int(len(images) * SPLIT_RATIO)

train_imgs = images[:split_idx]
val_imgs   = images[split_idx:]

train_ids = {img["id"] for img in train_imgs}
val_ids   = {img["id"] for img in val_imgs}

train_anns = [ann for ann in annotations if ann["image_id"] in train_ids]
val_anns   = [ann for ann in annotations if ann["image_id"] in val_ids]

# MAKE DIRECTORIES
for d in (TRAIN_DIR, VAL_DIR):
    d.mkdir(parents=True, exist_ok=True)

# COPY images over (no renaming)
def copy_split(img_list, target_dir):
    for img in img_list:
        fname = img["file_name"]
        matches = list(BASE_DIR.glob(f"*/{fname}"))
        if not matches:
            raise FileNotFoundError(f"Could not find {fname} under any subfolder of {BASE_DIR}")
        shutil.copy(matches[0], target_dir / fname)

copy_split(train_imgs, TRAIN_DIR)
copy_split(val_imgs,   VAL_DIR)

# VALIDATE: JSON vs FS for TRAIN
train_json_files = {img["file_name"] for img in train_imgs}
train_dir_files  = {p.name for p in TRAIN_DIR.iterdir() if p.is_file()}

missing_in_train = train_json_files - train_dir_files
extra_in_train   = train_dir_files  - train_json_files

if missing_in_train or extra_in_train:
    raise RuntimeError(
        f"TRAIN MISMATCH:\n"
        f"  in JSON but missing on disk: {sorted(missing_in_train)}\n"
        f"  on disk but not in JSON:     {sorted(extra_in_train)}"
    )

# VALIDATE: JSON vs FS for VAL
val_json_files = {img["file_name"] for img in val_imgs}
val_dir_files  = {p.name for p in VAL_DIR.iterdir() if p.is_file()}

missing_in_val = val_json_files - val_dir_files
extra_in_val   = val_dir_files  - val_json_files

if missing_in_val or extra_in_val:
    raise RuntimeError(
        f"VAL MISMATCH:\n"
        f"  in JSON but missing on disk: {sorted(missing_in_val)}\n"
        f"  on disk but not in JSON:     {sorted(extra_in_val)}"
    )

# SAVE the split COCO JSONs
base_cats = {"categories": coco["categories"]}

with open(TRAIN_JSON, "w", encoding="utf-8") as f:
    json.dump({**base_cats, "images": train_imgs, "annotations": train_anns}, f, indent=2)

with open(VAL_JSON, "w", encoding="utf-8") as f:
    json.dump({**base_cats, "images": val_imgs,   "annotations": val_anns},   f, indent=2)

print(f"{len(train_imgs)} train images → {TRAIN_JSON}")
print(f"{len(val_imgs)}   val images → {VAL_JSON}")
