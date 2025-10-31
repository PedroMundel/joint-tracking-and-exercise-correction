# train_keypoint_rcnn.py
import os, json, random, torch, numpy as np
from pathlib import Path
from copy import deepcopy

from torchvision.models.detection import (
    keypointrcnn_resnet50_fpn,
    KeypointRCNN_ResNet50_FPN_Weights,
)
from torchvision.datasets import CocoDetection
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm

# ---------- paths -----------------------------------------------------------
ROOT   = Path(__file__).parent / "data"
TR_DIR = ROOT / "train2017"
VL_DIR = ROOT / "val2017"
TR_JS  = ROOT / "coco_train.json"
VL_JS  = ROOT / "coco_val.json"
OUT    = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

# ---------- transforms ------------------------------------------------------
class AlbWrap:
    def __init__(self, train=False):
        ops = []
        if train:
            ops += [
                A.ColorJitter(0.2, 0.2, 0.2, 0.1, p=0.5),
                A.ISONoise((0.01, 0.05), (0.1, 0.5)),
                A.RandomBrightnessContrast(p=0.5),
            ]
        ops += [ToTensorV2()]
        self.aug = A.Compose(ops)

    # aceita 1 **ou** 2 argumentos -----------------------------------------
    def __call__(self, img, tgt=None):
        img_t = self.aug(image=np.array(img))["image"].float() / 255
        # Torchvision ≥0.14 envia tgt;  ≤0.13 não envia
        return (img_t, tgt) if tgt is not None else img_t


def collate(b):
    return tuple(zip(*b))


# ---------- proxy de acurácia ----------------------------------------------
def kp_acc(pred, gt, thr: float = 30.0) -> float:
    """
    PCK proxy: fração de keypoints visíveis cuja distância < `thr` px.
    Alinha predições e ground-truth 1-para-1 (min(P_pred, P_gt)).
    """
    P = min(pred.shape[0], gt.shape[0])
    if P == 0:
        return 0.0

    correct, total = 0, 0
    for i in range(P):
        vis = gt[i, :, 2] > 0  # só pontos anotados
        n_vis = vis.sum().item()
        if n_vis == 0:
            continue
        dist = torch.norm(pred[i, :, :2] - gt[i, :, :2], dim=-1)
        correct += ((dist < thr) & vis).sum().item()
        total += n_vis
    return correct / total if total else 0.0


# ---------- dataset com filtro de bbox --------------------------------------
class CocoDS(CocoDetection):
    def __getitem__(self, idx):
        img, anns = super().__getitem__(idx)
        anns = [a for a in anns if a["bbox"][2] > 1 and a["bbox"][3] > 1]
        return img, anns


# ---------- prepara targets --------------------------------------------------
def prep(tgts, dev):
    out = []
    for objs in tgts:
        ks, boxes, labs = [], [], []
        for o in objs:
            k = torch.tensor(o["keypoints"]).view(-1, 3)
            if (k[:, 2] > 0).sum() == 0:
                continue
            x, y, w, h = o["bbox"]
            boxes.append([x, y, x + w, y + h])
            ks.append(k)
            labs.append(o["category_id"])
        if boxes:
            out.append(
                {
                    "boxes": torch.tensor(boxes, device=dev),
                    "labels": torch.tensor(labs, device=dev),
                    "keypoints": torch.stack(ks).to(dev),
                }
            )
        else:
            out.append(None)
    return out


# ---------- loaders ----------------------------------------------------------
train_ds = CocoDS(TR_DIR, TR_JS, AlbWrap(True))
val_ds   = CocoDS(VL_DIR, VL_JS, AlbWrap())
tr_dl    = DataLoader(train_ds, 2, True,  collate_fn=collate)
vl_dl    = DataLoader(val_ds,   2, False, collate_fn=collate)

# ---------- modelo -----------------------------------------------------------
dev   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = keypointrcnn_resnet50_fpn(
    weights=KeypointRCNN_ResNet50_FPN_Weights.DEFAULT
).to(dev)
for p in model.backbone.body.parameters():
    p.requires_grad = False

opt   = torch.optim.SGD(model.parameters(), 0.005, 0.9, 1e-4)
sched = ReduceLROnPlateau(opt, "min", 0.5, 1)

EPOCHS, PAT = 15, 3
best = float("inf")
best_state = deepcopy(model.state_dict())
stale = 0  # contador para early-stop

# ---------- loop de treinamento ---------------------------------------------
for ep in range(EPOCHS):
    # ---- train --------------------------------------------------------------
    model.train()
    tl, nb = 0.0, 0
    acc_sum = acc_cnt = 0

    for imgs, tgts in tqdm(tr_dl, desc=f"Train {ep+1}"):
        bs = prep(tgts, dev)
        keep = [i for i, b in enumerate(bs) if b]
        if not keep:
            continue
        imgs = [imgs[i].to(dev) for i in keep]
        bs   = [bs[i] for i in keep]

        # forward + backward
        loss = sum(model(imgs, bs).values())
        if not torch.isfinite(loss):
            continue
        opt.zero_grad()
        loss.backward()
        opt.step()

        tl += loss.item()
        nb += 1

        # proxy de acurácia (sem gradiente)
        model.eval()
        with torch.no_grad():
            preds = model(imgs)
        model.train()

        for p, gt in zip(preds, bs):
            if "keypoints" in p and "keypoints" in gt:
                acc_sum += kp_acc(p["keypoints"].cpu(), gt["keypoints"].cpu())
                acc_cnt += 1

    tl /= max(nb, 1)
    train_acc = acc_sum / acc_cnt if acc_cnt else 0.0

    # ---- validação ----------------------------------------------------------
    model.train()   # ainda queremos cálculo de loss
    vl, nb = 0.0, 0
    v_acc_sum = v_acc_cnt = 0

    with torch.no_grad():
        for imgs, tgts in tqdm(vl_dl, desc=f"Val {ep+1}"):
            bs = prep(tgts, dev)
            keep = [i for i, b in enumerate(bs) if b]
            if not keep:
                continue
            imgs = [imgs[i].to(dev) for i in keep]
            bs   = [bs[i] for i in keep]

            loss = sum(model(imgs, bs).values())
            if not torch.isfinite(loss):
                continue
            vl += loss.item()
            nb += 1

            model.eval()
            preds = model(imgs)
            model.train()

            for p, gt in zip(preds, bs):
                if "keypoints" in p and "keypoints" in gt:
                    v_acc_sum += kp_acc(
                        p["keypoints"].cpu(), gt["keypoints"].cpu()
                    )
                    v_acc_cnt += 1

    vl       /= max(nb, 1)
    val_acc   = v_acc_sum / v_acc_cnt if v_acc_cnt else 0.0

    # ---- métricas + agendador LR -------------------------------------------
    print(
        f"Epoch {ep+1:02d}: train={tl:.3f} val={vl:.3f} | "
        f"accT={train_acc:.2%} accV={val_acc:.2%}"
    )
    sched.step(vl)

    # ---- early-stopping -----------------------------------------------------
    if vl + 1e-4 < best:
        best = vl
        best_state = deepcopy(model.state_dict())
        stale = 0
    else:
        stale += 1
        if stale >= PAT:
            print("Early stop")
            break

# ---------- salvar melhor estado -------------------------------------------
torch.save(best_state, OUT / "kp_rcnn_best.pth")
print("treino finalizado – modelo salvo em outputs/kp_rcnn_best.pth")
