"""
CervixAssist-BD — web app prototype (Streamlit).

A low-cost AI SECOND READER for Pap smear screening support in rural
Bangladesh. It is a screening support tool only — NOT a diagnosis.
A doctor makes the final decision.

Run:  streamlit run app.py
Works offline on localhost once the packages are installed.
No patient identifiers are collected anywhere in this app.
"""
import os

import numpy as np
import pandas as pd
from PIL import Image

import streamlit as st

from cervixassist_core import (AGE_GROUPS, CLASSES, GROUP_OF, HOSPITAL_NAMES,
                               IMAGE_QUALITIES, append_case, append_feedback,
                               gradcam_overlay, list_samples, load_model,
                               now_str, pilot_summary, predict, read_cases)

st.set_page_config(page_title="CervixAssist-BD — Pap Smear Second Reader",
                   page_icon="🔬", layout="centered")

# ------------------------------------------------------------------ model
@st.cache_resource(show_spinner="Loading model / মডেল লোড হচ্ছে…")
def get_model():
    return load_model()


# ------------------------------------------------------------------ header
st.title("🔬 CervixAssist-BD")
st.subheader("Pap Smear Second Reader / প্যাপ স্মিয়ার দ্বিতীয় পাঠক (সহায়ক সরঞ্জাম)")

st.warning(
    "⚠️ **Second reader only — a doctor makes the final decision. This is NOT a diagnosis.**\n\n"
    "⚠️ **এটি শুধুমাত্র একটি দ্বিতীয় পাঠক (সহায়ক) — চূড়ান্ত সিদ্ধান্ত ডাক্তারের। এটি রোগ নির্ণয় নয়।**"
)

with st.expander("About this tool / এই সরঞ্জাম সম্পর্কে"):
    st.markdown(
        """
- **What it does:** reads a single Pap smear **cell** image and suggests a cell type
  (5 classes), a screening group (Normal / Benign / Abnormal), a confidence score,
  and a Grad-CAM heatmap showing where the model looked.
- **কী করে:** একটি প্যাপ স্মিয়ার কোষের ছবি দেখে সম্ভাব্য কোষের ধরন, স্ক্রিনিং গ্রুপ ও
  হিটম্যাপ দেখায়।
- **What it does NOT do:** it does **not** diagnose cancer, and it must never be the
  only reader. It was trained on cropped single-cell images from the public
  SiPaKMeD dataset (Greece) and got 91.3% accuracy on a held-out test set.
  It has **not** been tested on Bangladeshi patients.
- **Important:** a photo of a whole microscope field (many cells together) is
  different from the single cropped cells it was trained on, so results on
  whole-field photos may be unreliable.
- **ক্লিনিক্যাল ব্যবহারের জন্য নয়:** এটি একটি গবেষণা প্রোটোটাইপ।
        """
    )

# ------------------------------------------------------------------ image input
st.header("1. Choose an image / ১. ছবি বাছুন")

samples = list_samples()
source_labels = ["Upload an image / ছবি আপলোড করুন",
                 "Try a sample image / নমুনা ছবি দিয়ে চেষ্টা করুন"]
source = st.radio("Image source / ছবির উৎস", source_labels, horizontal=True)

pil_img = None
image_source_name = ""
true_class = None

if source == source_labels[0]:
    up = st.file_uploader(
        "Upload a Pap smear cell image (BMP / JPG / PNG) / প্যাপ স্মিয়ার কোষের ছবি আপলোড করুন",
        type=["bmp", "jpg", "jpeg", "png"])
    if up is not None:
        pil_img = Image.open(up).convert("RGB")
        image_source_name = "upload"
else:
    if samples:
        names = [s[0] for s in samples]
        choice = st.selectbox("Sample images (public SiPaKMeD test set) / নমুনা ছবি",
                              names)
        sel = samples[names.index(choice)]
        pil_img = Image.open(sel[1]).convert("RGB")
        image_source_name = "sample:" + sel[0]
        true_class = sel[2]
    else:
        st.info("No sample images found in the samples/ folder.")

if pil_img is not None:
    st.image(pil_img, caption="Selected image / নির্বাচিত ছবি", width=256)
    if true_class:
        st.caption(f"This is a sample from the public test set. True class / আসল শ্রেণি: "
                   f"**{true_class}** ({GROUP_OF.get(true_class, '')})")

# ------------------------------------------------------------------ run model
st.header("2. Run CervixAssist-BD / ২. বিশ্লেষণ করুন")

if st.button("🔍 Analyse image / ছবি বিশ্লেষণ করুন",
             disabled=pil_img is None, type="primary"):
    if pil_img is not None:
        model = get_model()
        with st.spinner("Analysing / বিশ্লেষণ চলছে…"):
            overlay, pred_idx, probs = gradcam_overlay(model, pil_img)
        st.session_state["result"] = {
            "probs": probs,
            "pred_idx": pred_idx,
            "overlay": overlay,
            "image_source": image_source_name,
            "true_class": true_class,
        }

res = st.session_state.get("result")
if res:
    probs = res["probs"]
    pred_idx = res["pred_idx"]
    pred_class = CLASSES[pred_idx]
    group = GROUP_OF[pred_class]
    conf = float(probs[pred_idx]) * 100.0

    st.subheader("Result / ফলাফল")
    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted cell type / কোষের ধরন", pred_class)
    c2.metric("Screening group / স্ক্রিনিং গ্রুপ", group)
    c3.metric("Confidence / আস্থা", f"{conf:.1f}%")

    if group == "Abnormal":
        st.error("🚩 **Flag for expert review first / আগে বিশেষজ্ঞের পর্যালোচনার জন্য চিহ্নিত করুন** — "
                 "this cell was grouped as Abnormal. A doctor must check it. This is not a diagnosis.")
    elif group == "Benign":
        st.warning("Benign group — a doctor should still confirm this result. / "
                   "ডাক্তারের নিশ্চিতকরণ প্রয়োজন।")
    else:
        st.success("Normal group — remember the model can miss abnormal cells "
                   "(it missed about 7 in 100 in testing), so normal screening practice still applies. / "
                   "স্বাভাবিক স্ক্রিনিং প্রক্রিয়া অনুসরণ করুন।")

    if conf < 60.0:
        st.warning("Low confidence / কম আস্থা — expert review is especially important for this image.")

    st.markdown("**Top 3 predictions / শীর্ষ ৩টি সম্ভাবনা**")
    top3 = np.argsort(probs)[::-1][:3]
    df = pd.DataFrame({
        "Cell type / কোষের ধরন": [CLASSES[i] for i in top3],
        "Group / গ্রুপ": [GROUP_OF[CLASSES[i]] for i in top3],
        "Probability / সম্ভাবনা": [f"{probs[i]*100:.1f}%" for i in top3],
    })
    st.table(df)

    st.markdown("**Where the model looked (Grad-CAM) / মডেলটি কোথায় দেখেছে**")
    st.image(res["overlay"],
             caption="Heatmap overlay: red/yellow areas mattered most for the prediction. "
                     "If the heat is on the background instead of the cell, do not trust the prediction. / "
                     "লাল/হলুদ অংশ সবচেয়ে গুরুত্বপূর্ণ ছিল।",
             width=256)
    st.caption("Second reader only — a doctor makes the final decision. Not a diagnosis. / "
               "চূড়ান্ত সিদ্ধান্ত ডাক্তারের। এটি রোগ নির্ণয় নয়।")

# ------------------------------------------------------------------ pilot case log
st.header("3. Save this case to the pilot log / ৩. পাইলট লগে এই কেসটি সংরক্ষণ করুন")
st.markdown(
    "3-month pilot — Sakhipur, Shariatpur (5 hospitals, free checking). "
    "Each saved case is **fully anonymised**: the case ID (for example DP-001) "
    "is only the hospital code + a running number. "
    "**NEVER enter a patient name or any patient identifier.** / "
    "প্রতিটি কেস সম্পূর্ণ **বেনামি** — রোগীর নাম বা কোনো পরিচয় **কখনোই লিখবেন না।**"
)

if not res:
    st.info("Run an analysis above first — the prediction is filled in automatically. / "
            "আগে উপরে বিশ্লেষণ করুন — পূর্বাভাসটি নিজে থেকে পূরণ হয়ে যাবে।")
else:
    st.markdown(
        f"Prediction to be saved / সংরক্ষণের পূর্বাভাস: **{pred_class}** "
        f"({group}, {conf:.1f}%) — this is the model's suggestion only, not a diagnosis. / "
        f"এটি শুধু মডেলের পরামর্শ, রোগ নির্ণয় নয়।"
    )
    with st.form("case_log_form", clear_on_submit=True):
        c_hosp, c_age = st.columns(2)
        hosp = c_hosp.selectbox("Hospital / হাসপাতাল", HOSPITAL_NAMES)
        age_group = c_age.selectbox("Age group / বয়সের গ্রুপ", AGE_GROUPS)
        c_first, c_qual = st.columns(2)
        first_time = c_first.radio(
            "First time ever screened? / জীবনে প্রথমবার স্ক্রিনিং?",
            ["Yes", "No", "Unknown"], horizontal=True)
        quality = c_qual.selectbox("Image quality / ছবির মান", IMAGE_QUALITIES)
        expert_label = st.selectbox(
            "Expert's final label / বিশেষজ্ঞের চূড়ান্ত লেবেল "
            "(choose Pending if the expert has not decided yet / বিশেষজ্ঞ এখনো সিদ্ধান্ত না দিলে Pending)",
            ["Pending"] + CLASSES)
        c_ref, c_dest = st.columns(2)
        referral = c_ref.radio("Referral needed? / রেফারেল প্রয়োজন?",
                               ["No", "Yes"], horizontal=True)
        referral_dest = c_dest.text_input(
            "Referral destination (optional) / রেফারেলের গন্তব্য (ঐচ্ছিক)")
        time_taken = st.number_input(
            "Time taken for this case, seconds (optional, 0 = not recorded) / "
            "এই কেসে সময় লেগেছে, সেকেন্ড (ঐচ্ছিক, 0 = লেখা হয়নি)",
            min_value=0, value=0, step=5)
        case_submitted = st.form_submit_button(
            "💾 Save case to pilot log / কেসটি পাইলট লগে সংরক্ষণ করুন")

    if case_submitted:
        saved = append_case({
            "hospital": hosp,
            "age_group": age_group,
            "first_time_screened": first_time,
            "image_quality": quality,
            "predicted_class": pred_class,
            "predicted_group": group,
            "confidence_pct": f"{conf:.1f}",
            "expert_final_label": expert_label,
            "referral_needed": referral,
            "referral_destination": referral_dest.strip().replace("\n", " "),
            "time_seconds": int(time_taken) if time_taken else "",
        })
        st.success(
            f"Case saved / কেস সংরক্ষিত হয়েছে — Case ID: **{saved['case_id']}** "
            f"({saved['hospital']}). Expert agreement: **{saved['expert_agrees']}**. "
            f"No patient information was stored. / কোনো রোগীর তথ্য সংরক্ষণ করা হয়নি।")

# ------------------------------------------------------------------ feedback
st.header("4. Reviewer feedback / ৪. পর্যালোচকের মতামত")
st.markdown(
    "For doctors and lab staff checking this tool. "
    "**Please do NOT enter any patient name or patient information.** / "
    "অনুগ্রহ করে **রোগীর নাম বা কোনো রোগীর তথ্য লিখবেন না।**"
)

with st.form("feedback_form", clear_on_submit=True):
    role = st.selectbox("Your role / আপনার ভূমিকা",
                        ["Doctor / ডাক্তার", "Lab technologist / ল্যাব টেকনোলজিস্ট",
                         "Other / অন্যান্য"])
    hospital = st.text_input("Hospital name / হাসপাতালের নাম")
    agree = st.radio("Did you agree with the prediction? / আপনি কি পূর্বাভাসের সাথে একমত?",
                     ["Agree / একমত", "Disagree / একমত নই", "Not sure / নিশ্চিত নই"])
    heat = st.radio("Was the heatmap useful? / হিটম্যাপটি কি উপকারী ছিল?",
                    ["Yes / হ্যাঁ", "No / না", "Somewhat / কিছুটা"])
    comment = st.text_area("Comment (optional) / মন্তব্য (ঐচ্ছিক)")
    submitted = st.form_submit_button("Submit feedback / মতামত জমা দিন")

if submitted:
    r = st.session_state.get("result")
    append_feedback({
        "timestamp": now_str(),
        "reviewer_role": role.split(" / ")[0],
        "hospital": hospital.strip(),
        "image_source": r["image_source"] if r else "",
        "predicted_class": CLASSES[r["pred_idx"]] if r else "",
        "predicted_group": GROUP_OF[CLASSES[r["pred_idx"]]] if r else "",
        "confidence_pct": f"{float(r['probs'][r['pred_idx']])*100:.1f}" if r else "",
        "agree_with_prediction": agree.split(" / ")[0],
        "heatmap_useful": heat.split(" / ")[0],
        "comment": comment.strip().replace("\n", " "),
    })
    st.success("Thank you — your feedback was saved. / ধন্যবাদ — আপনার মতামত সংরক্ষিত হয়েছে।")

# ------------------------------------------------------------------ pilot summary
st.header("5. Pilot summary (3 months, 5 hospitals) / ৫. পাইলট সারাংশ (৩ মাস, ৫ হাসপাতাল)")
summary = pilot_summary()
if summary["total"] == 0:
    st.info("No cases in the pilot log yet. Saved cases will appear here. / "
            "পাইলট লগে এখনো কোনো কেস নেই। সংরক্ষিত কেস এখানে দেখা যাবে।")
else:
    s1, s2, s3 = st.columns(3)
    s1.metric("Total cases / মোট কেস", summary["total"])
    s2.metric("First-time screened / প্রথমবার স্ক্রিনিং",
              f"{summary['pct_first_time_screened']:.0f}%")
    s3.metric("Expert agreement / বিশেষজ্ঞের সম্মতি",
              f"{summary['pct_expert_agreement']:.0f}%"
              f"  (of {summary['expert_decided']} decided)")
    s4, s5 = st.columns(2)
    s4.metric("Flagged abnormal / অস্বাভাবিক চিহ্নিত",
              f"{summary['pct_flagged_abnormal']:.0f}%")
    s5.metric("Referred / রেফার করা হয়েছে", f"{summary['pct_referred']:.0f}%")

    st.markdown("**Cases per hospital / হাসপাতাল অনুযায়ী কেস**")
    hosp_df = pd.DataFrame(
        {"Hospital / হাসপাতাল": list(summary["per_hospital"].keys()),
         "Cases / কেস": list(summary["per_hospital"].values())})
    st.table(hosp_df)

    with st.expander("All logged cases / সব লগ করা কেস"):
        st.dataframe(pd.DataFrame(read_cases()), width="stretch")
    st.caption("These numbers describe the pilot only. Expert agreement is counted "
               "only for cases where the expert has given a final label. "
               "Second reader only — not a diagnosis. / এই সংখ্যাগুলো শুধু পাইলটের জন্য।")

st.divider()
st.caption("CervixAssist-BD — research prototype by Raisa Ahmed Mim. Screening support only, "
           "not a medical device and not a diagnosis. Real patient images must only be used with "
           "written hospital permission and ethics approval.")
