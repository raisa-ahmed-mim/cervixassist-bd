"""
CervixAssist-BD — core model logic shared by the Streamlit app (app.py)
and the end-to-end test (test_webapp.py).

Loads the saved model cervixassist_mobilenetv2.pt (MobileNetV2, frozen
ImageNet backbone + trained classifier head, 5 SiPaKMeD classes, 128x128
input) and provides prediction + Grad-CAM, exactly as in
train_cervixassist.py.

IMPORTANT: CervixAssist-BD is a screening SUPPORT / second-reader tool.
It does not diagnose cancer. A doctor makes the final decision.
"""
import csv
import os
from datetime import datetime

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torchvision import models, transforms

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE, "cervixassist_mobilenetv2.pt")
FEEDBACK_CSV = os.path.join(BASE, "feedback.csv")
PILOT_CASES_CSV = os.path.join(BASE, "pilot_cases.csv")
SAMPLES_DIR = os.path.join(BASE, "samples")

# The 5 hospitals of the 3-month pilot in Sakhipur, Shariatpur (agreed to
# free checking), plus "Other" for any facility outside the pilot list.
# Prefixes are used to build anonymised case IDs, e.g. DP-001.
HOSPITALS = [
    ("Doctors Point", "DP"),
    ("Sajida Foundation Hospital", "SF"),
    ("Sakhipur Diagnostic Hospital", "SD"),
    ("Meghna Hospital", "MH"),
    ("Padma Hospital", "PH"),
    ("Other", "OT"),
]
HOSPITAL_NAMES = [name for name, _ in HOSPITALS]
HOSPITAL_PREFIX = dict(HOSPITALS)

AGE_GROUPS = ["<30", "30-39", "40-49", "50-60", ">60"]
IMAGE_QUALITIES = ["Good", "Acceptable", "Poor"]

IMG_SIZE = 128
CLASSES = ["Dyskeratotic", "Koilocytotic", "Metaplastic", "Parabasal",
           "Superficial-Intermediate"]
GROUP_OF = {
    "Dyskeratotic": "Abnormal",
    "Koilocytotic": "Abnormal",
    "Metaplastic": "Benign",
    "Parabasal": "Normal",
    "Superficial-Intermediate": "Normal",
}

eval_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def load_model(path=MODEL_PATH):
    """Build the exact architecture from training and load saved weights."""
    model = models.mobilenet_v2(weights=None)
    model.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(1280, 5))
    state = torch.load(path, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model


def predict(model, pil_img):
    """Return (probs np.array shape (5,), pred_idx int) for a PIL image."""
    x = eval_tf(pil_img.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        logits = model(x)
    probs = torch.softmax(logits, dim=1)[0].numpy()
    return probs, int(probs.argmax())


def jet_colormap(v):
    """v: HxW float in [0,1] -> HxWx3 uint8, simple jet-like map (as in training)."""
    v = np.clip(v, 0, 1)
    r = np.clip(1.5 - np.abs(4 * v - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * v - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * v - 1), 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def gradcam_overlay(model, pil_img, target_idx=None):
    """
    Grad-CAM for the predicted class (or target_idx), following the same
    approach as train_cervixassist.py: hooks on model.features[-1],
    channel weights = mean gradient, ReLU, normalise, overlay on the
    128x128 image. Returns (overlay PIL image, pred_idx, probs).
    """
    img = pil_img.convert("RGB")
    x = eval_tf(img).unsqueeze(0)
    probs, pred_idx = predict(model, img)
    if target_idx is None:
        target_idx = pred_idx

    target_layer = model.features[-1]
    store = {}
    h1 = target_layer.register_forward_hook(
        lambda m, i, o: store.__setitem__("a", o.detach()))
    h2 = target_layer.register_full_backward_hook(
        lambda m, gi, go: store.__setitem__("g", go[0].detach()))
    try:
        model.zero_grad()
        logits = model(x)
        logits[0, target_idx].backward()
    finally:
        h1.remove()
        h2.remove()

    a = store["a"][0]            # C x H x W
    g = store["g"][0]            # C x H x W
    w = g.mean(dim=(1, 2))       # C
    cam = torch.relu((w[:, None, None] * a).sum(0))
    cam = cam - cam.min()
    if cam.max() > 0:
        cam = cam / cam.max()
    cam_np = nn.functional.interpolate(
        cam[None, None], size=(IMG_SIZE, IMG_SIZE),
        mode="bilinear", align_corners=False)[0, 0].numpy()

    base_img = img.resize((IMG_SIZE, IMG_SIZE))
    base = np.asarray(base_img).astype(np.float32)
    heat = jet_colormap(cam_np).astype(np.float32)
    overlay = np.clip(0.55 * base + 0.45 * heat, 0, 255).astype(np.uint8)
    return Image.fromarray(overlay), pred_idx, probs


def list_samples():
    """Sample images available in samples/: list of (label_for_ui, path, true_class)."""
    out = []
    if os.path.isdir(SAMPLES_DIR):
        for f in sorted(os.listdir(SAMPLES_DIR)):
            if f.lower().endswith((".bmp", ".jpg", ".jpeg", ".png")):
                # names look like sample_<class>_<GROUP>.bmp
                stem = os.path.splitext(f)[0]
                parts = stem.split("_")
                true_class = parts[1].replace("-", " ").title().replace(" ", "-") if len(parts) > 1 else ""
                # recover canonical class name (handles Superficial-Intermediate)
                for c in CLASSES:
                    if c.lower() == (parts[1].lower() if len(parts) > 1 else ""):
                        true_class = c
                        break
                out.append((f, os.path.join(SAMPLES_DIR, f), true_class))
    return out


FEEDBACK_FIELDS = ["timestamp", "reviewer_role", "hospital", "image_source",
                   "predicted_class", "predicted_group", "confidence_pct",
                   "agree_with_prediction", "heatmap_useful", "comment"]


def append_feedback(row):
    """Append one feedback row (dict) to feedback.csv, creating it with a header if needed."""
    new_file = not os.path.exists(FEEDBACK_CSV)
    with open(FEEDBACK_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FEEDBACK_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in FEEDBACK_FIELDS})


def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# ------------------------------------------------------------------ pilot case log
CASE_FIELDS = ["timestamp", "hospital", "case_id", "age_group",
               "first_time_screened", "image_quality",
               "predicted_class", "predicted_group", "confidence_pct",
               "expert_final_label", "expert_agrees",
               "referral_needed", "referral_destination", "time_seconds"]


def read_cases(csv_path=None):
    """Return the pilot case rows as a list of dicts ([] if no file / empty)."""
    path = csv_path or PILOT_CASES_CSV
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r.get("case_id")]


def expert_agreement(expert_final_label, predicted_class):
    """Agree / Disagree / Pending from the expert's final label vs the prediction."""
    label = (expert_final_label or "").strip()
    if not label or label == "Pending":
        return "Pending"
    return "Agree" if label == predicted_class else "Disagree"


def next_case_id(hospital, csv_path=None):
    """Next sequential anonymised case ID for a hospital, e.g. DP-001, DP-002.

    The ID contains only the hospital prefix and a running number — never
    any patient name or identifier.
    """
    prefix = HOSPITAL_PREFIX.get(hospital, "OT")
    n = sum(1 for r in read_cases(csv_path) if r.get("hospital") == hospital)
    return f"{prefix}-{n + 1:03d}"


def append_case(row, csv_path=None):
    """Append one anonymised pilot case row to pilot_cases.csv.

    Auto-fills case_id (sequential per hospital) and expert_agrees
    (from expert_final_label vs predicted_class) when not supplied.
    Returns the row exactly as saved.
    """
    path = csv_path or PILOT_CASES_CSV
    row = dict(row)
    if not row.get("case_id"):
        row["case_id"] = next_case_id(row.get("hospital", "Other"), path)
    if not row.get("expert_agrees"):
        row["expert_agrees"] = expert_agreement(row.get("expert_final_label"),
                                                row.get("predicted_class"))
    if not row.get("timestamp"):
        row["timestamp"] = now_str()
    new_file = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CASE_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in CASE_FIELDS})
    return {k: row.get(k, "") for k in CASE_FIELDS}


def pilot_summary(csv_path=None):
    """Summary numbers for the 3-month pilot, computed from pilot_cases.csv.

    Returns a dict: total, per_hospital {name: count}, and percentages
    (0.0 when there is nothing to divide by, so an empty log is safe):
    pct_first_time_screened (of all cases), pct_expert_agreement (of cases
    where the expert has given a final label, i.e. Agree/(Agree+Disagree)),
    pct_flagged_abnormal (predicted group == Abnormal, of all cases),
    pct_referred (referral_needed == Yes, of all cases).
    """
    rows = read_cases(csv_path)
    total = len(rows)
    per_hospital = {name: 0 for name in HOSPITAL_NAMES}
    for r in rows:
        per_hospital[r.get("hospital", "Other")] = \
            per_hospital.get(r.get("hospital", "Other"), 0) + 1

    def pct(part, whole):
        return round(100.0 * part / whole, 1) if whole else 0.0

    agree = sum(1 for r in rows if r.get("expert_agrees") == "Agree")
    disagree = sum(1 for r in rows if r.get("expert_agrees") == "Disagree")
    return {
        "total": total,
        "per_hospital": per_hospital,
        "pct_first_time_screened": pct(
            sum(1 for r in rows if r.get("first_time_screened") == "Yes"), total),
        "pct_expert_agreement": pct(agree, agree + disagree),
        "expert_decided": agree + disagree,
        "pct_flagged_abnormal": pct(
            sum(1 for r in rows if r.get("predicted_group") == "Abnormal"), total),
        "pct_referred": pct(
            sum(1 for r in rows if r.get("referral_needed") == "Yes"), total),
    }
