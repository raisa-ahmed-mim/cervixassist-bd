"""
CervixAssist-BD: lightweight, explainable Pap smear cell classification.

Model: MobileNetV2 (ImageNet pretrained), backbone frozen, classifier head
trained on cached backbone features, then (briefly) the last backbone block
is fine-tuned end-to-end. The version with the better VALIDATION accuracy
is kept as the final model and evaluated once on the held-out test set.

Dataset: SiPaKMeD (Plissiti et al., ICIP 2018), official download from
https://www.cs.uoi.gr/~marina/sipakmed.html
5 classes -> also grouped into 3 classes:
  Normal   = Superficial-Intermediate + Parabasal
  Benign   = Metaplastic
  Abnormal = Koilocytotic + Dyskeratotic

No scikit-learn dependency: metrics are computed directly with numpy.
"""
import json, os, random, time
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

SEED = 42
IMG_SIZE = 128
BATCH = 64
DEVICE = "cpu"
BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "data", "sipakmed")
OUT_JSON = os.path.join(BASE, "model_results.json")
MODEL_PATH = os.path.join(BASE, "cervixassist_mobilenetv2.pt")
GRADCAM_DIR = os.path.join(BASE, "gradcam")

CLASSES = ["Dyskeratotic", "Koilocytotic", "Metaplastic", "Parabasal",
           "Superficial-Intermediate"]
GROUP = {  # 5-class index -> 3-class index (0 Normal, 1 Benign, 2 Abnormal)
    0: 2,  # Dyskeratotic -> Abnormal
    1: 2,  # Koilocytotic -> Abnormal
    2: 1,  # Metaplastic -> Benign
    3: 0,  # Parabasal -> Normal
    4: 0,  # Superficial-Intermediate -> Normal
}
GROUPS = ["Normal", "Benign", "Abnormal"]

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.set_num_threads(max(1, os.cpu_count() or 1))

# ---------------------------------------------------------------- data
def collect():
    items = []  # (path, label5)
    counts = {}
    for idx, cls in enumerate(CLASSES):
        d = os.path.join(DATA_DIR, cls)
        files = sorted(f for f in os.listdir(d)
                       if f.lower().endswith((".bmp", ".jpg", ".png")))
        counts[cls] = len(files)
        items += [(os.path.join(d, f), idx) for f in files]
    return items, counts

def stratified_split(items):
    by = {}
    for it in items:
        by.setdefault(it[1], []).append(it)
    train, val, test = [], [], []
    rng = random.Random(SEED)
    for label, lst in by.items():
        lst = lst[:]
        rng.shuffle(lst)
        n = len(lst); n_test = int(round(n * 0.15)); n_val = int(round(n * 0.15))
        test += lst[:n_test]; val += lst[n_test:n_test + n_val]; train += lst[n_test + n_val:]
    rng.shuffle(train); rng.shuffle(val); rng.shuffle(test)
    return train, val, test

eval_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
train_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(20),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

class CellDS(Dataset):
    def __init__(self, items, tf):
        self.items, self.tf = items, tf
    def __len__(self):
        return len(self.items)
    def __getitem__(self, i):
        path, label = self.items[i]
        img = Image.open(path).convert("RGB")
        return self.tf(img), label, path

# ---------------------------------------------------------------- metrics
def metrics_from_cm(cm):
    cm = np.asarray(cm, dtype=float)
    n = cm.sum()
    acc = float(np.trace(cm) / n) if n else 0.0
    per = {}
    for i in range(cm.shape[0]):
        tp = cm[i, i]; fp = cm[:, i].sum() - tp; fn = cm[i, :].sum() - tp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per[i] = {"precision": round(float(prec), 4), "recall": round(float(rec), 4),
                  "f1": round(float(f1), 4), "support": int(cm[i, :].sum())}
    return acc, per

def evaluate(model, loader):
    model.eval()
    cm5 = np.zeros((5, 5), dtype=int)
    cm3 = np.zeros((3, 3), dtype=int)
    paths_all, true_all, pred_all = [], [], []
    with torch.no_grad():
        for x, y, paths in loader:
            logits = model(x)
            pred = logits.argmax(1).numpy()
            y = y.numpy()
            for t, p in zip(y, pred):
                cm5[t, p] += 1
                cm3[GROUP[int(t)], GROUP[int(p)]] += 1
            paths_all += list(paths); true_all += list(y); pred_all += list(pred)
    return cm5, cm3, paths_all, np.array(true_all), np.array(pred_all)

# ---------------------------------------------------------------- main
def main():
    t_start = time.time()
    items, counts = collect()
    print("class counts:", counts, "total:", len(items), flush=True)
    train, val, test = stratified_split(items)
    print(f"split train/val/test = {len(train)}/{len(val)}/{len(test)}", flush=True)

    weights = models.MobileNet_V2_Weights.IMAGENET1K_V1
    model = models.mobilenet_v2(weights=weights)
    for p in model.features.parameters():
        p.requires_grad = False
    model.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(1280, 5))

    # ---- Phase A: cache frozen-backbone features, train head on them
    def cache(items_list, tf):
        ds = CellDS(items_list, tf)
        dl = DataLoader(ds, batch_size=BATCH, shuffle=False, num_workers=0)
        feats, labels = [], []
        model.eval()
        with torch.no_grad():
            for x, y, _ in dl:
                f = model.features(x)
                f = nn.functional.adaptive_avg_pool2d(f, 1).flatten(1)
                feats.append(f.numpy()); labels.append(y.numpy())
        return np.concatenate(feats), np.concatenate(labels)

    print("caching features...", flush=True)
    Xtr, ytr = cache(train, eval_tf)
    Xva, yva = cache(val, eval_tf)
    print("cached", Xtr.shape, Xva.shape, f"{time.time()-t_start:.0f}s", flush=True)

    head = nn.Sequential(nn.Dropout(0.2), nn.Linear(1280, 5))
    opt = torch.optim.Adam(head.parameters(), lr=1e-3, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    Xtr_t = torch.tensor(Xtr); ytr_t = torch.tensor(ytr)
    for epoch in range(60):
        head.train()
        perm = torch.randperm(len(Xtr_t))
        for i in range(0, len(perm), 256):
            idx = perm[i:i + 256]
            opt.zero_grad()
            loss = crit(head(Xtr_t[idx]), ytr_t[idx])
            loss.backward(); opt.step()
    with torch.no_grad():
        va_pred = head(torch.tensor(Xva)).argmax(1).numpy()
    val_acc_head = float((va_pred == yva).mean())
    print(f"head-only val accuracy (5-class): {val_acc_head:.4f}", flush=True)
    # put trained head into the model
    model.classifier = head

    # ---- Phase B: brief fine-tune of last backbone block + head
    ft_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    for layer in model.features[14:]:
        for p in layer.parameters():
            p.requires_grad = True
    train_dl = DataLoader(CellDS(train, train_tf), batch_size=32, shuffle=True, num_workers=0)
    val_dl = DataLoader(CellDS(val, eval_tf), batch_size=BATCH, shuffle=False, num_workers=0)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=1e-4, weight_decay=1e-4)
    best_val, best_state = -1.0, None
    for epoch in range(3):
        model.train()
        for x, y, _ in train_dl:
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward(); opt.step()
        cm5, _, _, _, _ = evaluate(model, val_dl)
        va = float(np.trace(cm5) / cm5.sum())
        print(f"fine-tune epoch {epoch+1}: val accuracy {va:.4f} "
              f"({time.time()-t_start:.0f}s elapsed)", flush=True)
        if va > best_val:
            best_val = va
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    print(f"head-only val {val_acc_head:.4f} vs fine-tuned val {best_val:.4f}", flush=True)
    if best_val >= val_acc_head and best_state is not None:
        model.load_state_dict(best_state)
        final_kind = "MobileNetV2, backbone frozen except last block fine-tuned (3 epochs), classifier head trained on backbone features"
        final_val = best_val
    else:
        model.load_state_dict(ft_state)
        final_kind = "MobileNetV2, frozen backbone, classifier head trained on backbone features (fine-tuning did not improve validation accuracy, so it was not kept)"
        final_val = val_acc_head

    # ---- test evaluation (once, held-out)
    test_dl = DataLoader(CellDS(test, eval_tf), batch_size=BATCH, shuffle=False, num_workers=0)
    cm5, cm3, test_paths, y_true, y_pred = evaluate(model, test_dl)
    acc5, per5 = metrics_from_cm(cm5)
    acc3, per3 = metrics_from_cm(cm3)
    abn = per3[2]  # Abnormal group
    print("TEST 5-class acc:", acc5)
    print("TEST 3-class acc:", acc3)
    print("Abnormal (3-class) recall/sensitivity:", abn["recall"])

    # ---- model size + CPU inference time
    torch.save(model.state_dict(), MODEL_PATH)
    size_mb = os.path.getsize(MODEL_PATH) / (1024 * 1024)
    model.eval()
    eval_ds = CellDS(test, eval_tf)
    sample = [eval_ds[i][0] for i in range(min(100, len(test)))]
    xb = torch.stack(sample)
    with torch.no_grad():
        model(xb[:5])  # warm-up
        t0 = time.time()
        for i in range(len(xb)):
            model(xb[i:i + 1])
        infer_ms = (time.time() - t0) / len(xb) * 1000.0

    results = {
        "dataset": "SiPaKMeD (Plissiti et al., ICIP 2018), official download https://www.cs.uoi.gr/~marina/sipakmed.html (per-class .7z archives from cs.uoi.gr/~marina/SIPAKMED/)",
        "total_images": int(len(items)),
        "class_counts": counts,
        "split": {"train": len(train), "val": len(val), "test": len(test),
                  "method": "stratified per class, 70/15/15, seed 42"},
        "input_size": IMG_SIZE,
        "model": final_kind,
        "validation_accuracy_5class": round(float(final_val), 4),
        "test_accuracy_5class": round(acc5, 4),
        "test_accuracy_3class": round(acc3, 4),
        "per_class_5": {CLASSES[i]: per5[i] for i in range(5)},
        "per_class_3": {GROUPS[i]: per3[i] for i in range(3)},
        "abnormal_sensitivity_3class": abn["recall"],
        "abnormal_precision_3class": abn["precision"],
        "confusion_matrix_5class_rows_true_cols_pred": cm5.tolist(),
        "confusion_matrix_3class_rows_true_cols_pred": cm3.tolist(),
        "class_order_5": CLASSES,
        "class_order_3": GROUPS,
        "model_size_mb": round(float(size_mb), 2),
        "cpu_inference_ms_per_image": round(float(infer_ms), 1),
        "hardware": "CPU only (shared cloud VM, ~1.5 CPUs, no GPU)",
        "total_training_seconds": round(time.time() - t_start, 1),
    }
    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2), flush=True)

    # ---- Grad-CAM on selected test images
    make_gradcam(model, test_paths, y_true, y_pred)
    print("done in", round(time.time() - t_start, 1), "s", flush=True)

# ---------------------------------------------------------------- Grad-CAM
def jet_colormap(v):
    """v: HxW float in [0,1] -> HxWx3 uint8, simple jet-like map."""
    v = np.clip(v, 0, 1)
    r = np.clip(1.5 - np.abs(4 * v - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * v - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * v - 1), 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)

def make_gradcam(model, paths, y_true, y_pred):
    os.makedirs(GRADCAM_DIR, exist_ok=True)
    target_layer = model.features[-1]
    acts, grads = {}, {}
    h1 = target_layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o.detach()))
    h2 = target_layer.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("g", go[0].detach()))

    def pick(want_true_group, want_correct, limit):
        out = []
        for p, t, pr in zip(paths, y_true, y_pred):
            if GROUP[int(t)] != want_true_group:
                continue
            correct = (t == pr)
            if correct == want_correct:
                out.append((p, int(t), int(pr)))
            if len(out) >= limit:
                break
        return out

    chosen = (pick(2, True, 2) + pick(0, True, 1) + pick(2, False, 1))
    if len(chosen) < 4:  # top up with any abnormal examples
        chosen += [c for c in pick(2, True, 4) if c not in chosen][:4 - len(chosen)]
    model.eval()
    for k, (path, t, pr) in enumerate(chosen[:4]):
        img = Image.open(path).convert("RGB")
        x = eval_tf(img).unsqueeze(0)
        x.requires_grad_(False)
        model.zero_grad()
        logits = model(x)
        logits[0, pr].backward()
        a = acts["a"][0]           # C x H x W
        g = grads["g"][0]          # C x H x W
        w = g.mean(dim=(1, 2))     # C
        cam = torch.relu((w[:, None, None] * a).sum(0))
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()
        cam_np = nn.functional.interpolate(cam[None, None], size=(IMG_SIZE, IMG_SIZE),
                                           mode="bilinear", align_corners=False)[0, 0].numpy()
        base_img = img.resize((IMG_SIZE, IMG_SIZE))
        base = np.asarray(base_img).astype(np.float32)
        heat = jet_colormap(cam_np).astype(np.float32)
        overlay = np.clip(0.55 * base + 0.45 * heat, 0, 255).astype(np.uint8)
        side = Image.new("RGB", (IMG_SIZE * 2 + 8, IMG_SIZE), (255, 255, 255))
        side.paste(base_img, (0, 0))
        side.paste(Image.fromarray(overlay), (IMG_SIZE + 8, 0))
        out = os.path.join(GRADCAM_DIR, f"gradcam_{k+1}_{CLASSES[t]}_pred_{CLASSES[pr]}.png".replace("/", "-"))
        side.save(out)
        print("saved", out, f"(true={CLASSES[t]}, pred={CLASSES[pr]})", flush=True)
    h1.remove(); h2.remove()

if __name__ == "__main__":
    main()
