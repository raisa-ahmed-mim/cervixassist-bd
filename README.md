# CervixAssist-BD

A lightweight, explainable deep learning system that works as an AI **second reader** for Pap smear screening in rural hospitals of Bangladesh — small enough (8.7 MB) to run on an ordinary CPU, with Grad-CAM heatmaps so a human expert can see what the model looked at.

> ⚠️ **Disclaimer: CervixAssist-BD is a screening SUPPORT tool — a second reader only. It is NOT a diagnostic tool and must never be the only reader. A human expert always makes the final decision.**

## The problem

In rural Bangladesh, most women are never screened for cervical cancer. National survey data suggest that only about **8.3% of women in Bangladesh have ever been screened**. A Pap smear slide has to be read by a trained cytopathologist, and those experts are concentrated in the big cities. For a rural woman, getting checked means a long, expensive trip — so many are checked too late, or never. This project asks a simple question: can a small, free-to-run computer system do the *first* reading of a cell image inside the rural hospital's own lab, flag the abnormal cases, and send them to the expert first?

## What it does

- **Classifies Pap smear cell images** into the 5 SiPaKMeD cell classes (Dyskeratotic, Koilocytotic, Metaplastic, Parabasal, Superficial-Intermediate), and groups them into the 3 screening groups that matter: **Normal / Benign / Abnormal**.
- **Runs on CPU** — a MobileNetV2 model of 8.7 MB, ~42 ms per image on an ordinary computer, no GPU needed.
- **Explains itself** with a Grad-CAM heatmap showing which part of the cell the model looked at.
- **Web app for hospital staff** (Streamlit, English + Bangla labels): upload a cell image, see the prediction, confidence, top-3 probabilities and heatmap. Cases predicted abnormal or low-confidence are flagged for expert review first.
- **Anonymised pilot case log** — staff can save each case (hospital, automatic case code, age group, first-screening status, image quality, prediction, expert's final label, referral) to `pilot_cases.csv`. **No patient names or identifiers are collected, ever.**
- **Reviewer feedback form** — doctors and lab staff record whether they agreed with the prediction and whether the heatmap was useful, saved to `feedback.csv`.
- **Live pilot summary panel** in the app: total cases, cases per hospital, % first-time screened, % expert agreement, % flagged abnormal, % referred.

## Results (held-out test set, SiPaKMeD)

The model was trained and tested on the public SiPaKMeD dataset (4,049 single-cell images; stratified 70/15/15 split, seed 42; test set = 608 images it had never seen). Full numbers are in [`model_results.json`](model_results.json).

| Metric | Result |
|---|---|
| 5-class accuracy | **91.3%** (95% CI 88.8–93.3) |
| 3-class accuracy (Normal / Benign / Abnormal) | **93.1%** |
| Abnormal sensitivity | **93.1%** — 229 of 246 abnormal cells found |
| Abnormal cells missed | **17 of 246** — this is exactly why it is a second reader, never the only reader |
| Model size | 8.7 MB |
| Speed | ~42 ms per image on CPU |

Weakest classes are Koilocytotic and Metaplastic, which the model sometimes confuses with each other. These results are on public data from Greece — **the model has not yet been validated on Bangladeshi patients**, and it was trained on cropped images of single cells, so photos of a whole microscope field (many cells together) may behave differently.

## How to run the app

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501 in a browser. Upload a Pap smear **cell** image (BMP/JPG/PNG) and press **Analyse**.

Notes:

- The trained weights (`cervixassist_mobilenetv2.pt`) are included in this repo.
- `pilot_cases.csv` and `feedback.csv` are **created locally by the app** on first use. They contain pilot data and are deliberately **not** committed to this repository (see `.gitignore`).
- The `samples/` demo images are **not** included here, because they come from the SiPaKMeD dataset, which is not ours to redistribute (see below). Without them the app still works — just upload a cell image. If you download SiPaKMeD yourself, you can place sample images in a `samples/` folder next to `app.py`.

## Training

```bash
python train_cervixassist.py
```

This trains the classifier head on a frozen, ImageNet-pretrained MobileNetV2 backbone (128×128 input). It expects the SiPaKMeD images locally — see the dataset note below. A fine-tune of the last backbone block was tried and performed worse on validation (88.3% vs 92.9% head-only), so it was not kept.

## Dataset — SiPaKMeD (not included)

The SiPaKMeD dataset is **not included in this repository** and is **not ours to redistribute**. Download it from the official source at the University of Ioannina:

- https://www.cs.uoi.gr/~marina/sipakmed.html

Please cite the dataset paper if you use it:

> Plissiti, M. E., Dimitrakopoulos, P., Sfikas, G., Nikou, C., Krikoni, O., & Charchanti, A. (2018). *SIPaKMeD: A New Dataset for Feature and Image Based Classification of Normal and Pathological Cervix Cells in Pap Smear Images.* IEEE International Conference on Image Processing (ICIP 2018).

## Hospital pilot

Five hospitals in **Sakhipur, Shariatpur** — Doctors Point, Sajida Foundation Hospital, Sakhipur Diagnostic Hospital, Meghna Hospital, and Padma Hospital — have agreed to a **three-month pilot**: the web app has been shared with them so their staff can check cases with it and record each case in the anonymised case log (three hospitals offering checking free, two at low cost). The tool is designed for rural medical facilities across Bangladesh, for **professional use by medical staff only — it is not a public/self-diagnosis app**.

**No pilot data has been collected yet**, so this repository and the paper report the model results and the pilot design only — no hospital results are claimed. Real patient images will only be used after written permission from the hospitals and ethics approval.

The preprint is included as [`CervixAssist-BD-paper.pdf`](CervixAssist-BD-paper.pdf).

## Author

**Raisa Ahmed Mim** — Sakhipur, Shariatpur / Dhaka, Bangladesh.
Independent researcher.

## License

Code released under the [MIT License](LICENSE) — © 2026 Raisa Ahmed Mim. The SiPaKMeD dataset is **not** covered by this license and remains under its own terms (see the dataset note above).
