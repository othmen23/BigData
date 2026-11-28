import sys
import base64
from pathlib import Path
from io import BytesIO

import numpy as np
import pandas as pd
import streamlit as st
import torch

ROOT = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT / "src" / "models"))
sys.path.insert(0, str(ROOT / "src" / "preprocessing"))

from model_3dcnn_brnn import CNN3DBRNN
from preprocess_images import (
    load_nifti,
    to_ras,
    resample,
    normalise_and_crop
)

EXPERIMENT = ROOT / "Data_small_136" / "experiments" / "oasis2_progress"
MANIFEST = ROOT / "Data_small_136" / "manifests" / "oasis2_progress_manifest.csv"
PREDICTIONS = EXPERIMENT / "predictions.csv"
RAW_ROOT = ROOT / "Data" / "OAS2_RAW_PART1" / "OAS2_RAW_PART1"

CHECKPOINTS = [
    EXPERIMENT / "model_fold_1.pt",
    EXPERIMENT / "model_fold_2.pt"
]

st.set_page_config(
    page_title="NeuroPath | MRI Research",
    page_icon="🧠",
    layout="wide"
)

# ---------- ANIMATED BACKGROUND ----------

background_candidates = [
    ROOT / "Data_small_136" / "preprocessed" / "qc_preprocessed.png",
    ROOT / "Data_small" / "preprocessed" / "qc_preprocessed.png"
]

background_image = ""

for candidate in background_candidates:
    if candidate.exists():
        encoded = base64.b64encode(candidate.read_bytes()).decode()
        background_image = f"data:image/png;base64,{encoded}"
        break

if background_image:
    background_css = f"""
        background-image:
            linear-gradient(rgba(7, 18, 38, 0.91), rgba(7, 25, 43, 0.88)),
            url("{background_image}");
        background-size: cover, 135% auto;
        background-position: center, 0% 50%;
        animation: backgroundMove 55s ease-in-out infinite alternate;
    """
else:
    background_css = """
        background:
            radial-gradient(circle at 15% 20%, #174b62, transparent 40%),
            radial-gradient(circle at 85% 75%, #49366d, transparent 40%),
            #071226;
        background-size: 180% 180%;
        animation: backgroundMove 25s ease-in-out infinite alternate;
    """

st.markdown(f"""
<style>
@keyframes backgroundMove {{
    0% {{ background-position: center, 0% 50%; }}
    100% {{ background-position: center, 100% 50%; }}
}}

.stApp {{
    {background_css}
    background-attachment: fixed;
}}

header[data-testid="stHeader"] {{
    background: transparent;
}}

.block-container {{
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}}

h1, h2, h3, p, label, .stMarkdown {{
    color: #f1f5f9;
}}

.hero {{
    padding: 34px;
    border: 1px solid rgba(255,255,255,0.16);
    border-radius: 24px;
    background: linear-gradient(
        120deg,
        rgba(16, 185, 170, 0.20),
        rgba(79, 70, 229, 0.20),
        rgba(255,255,255,0.06)
    );
    backdrop-filter: blur(12px);
    margin-bottom: 24px;
}}

.hero h1 {{
    font-size: 42px;
    font-weight: 800;
    margin-bottom: 8px;
    color: #ffffff;
}}

.hero p {{
    color: #cbd5e1;
    font-size: 16px;
}}

.eyebrow {{
    color: #5eead4;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 3px;
}}

.glass {{
    background: rgba(15, 30, 52, 0.78);
    border: 1px solid rgba(255,255,255,0.13);
    border-radius: 18px;
    padding: 20px;
    backdrop-filter: blur(10px);
}}

.arabic {{
    direction: rtl;
    text-align: right;
    font-size: 20px;
    line-height: 2;
    color: #e2e8f0;
    background: rgba(13, 148, 136, 0.15);
    border-right: 4px solid #2dd4bf;
    border-radius: 12px;
    padding: 18px;
}}

.small-note {{
    color: #a5b4c8;
    font-size: 13px;
}}

div[data-testid="stMetric"] {{
    background: rgba(15, 30, 52, 0.82);
    border: 1px solid rgba(255,255,255,0.13);
    padding: 16px;
    border-radius: 16px;
}}

div[data-testid="stMetricLabel"] p {{
    color: #a5b4c8 !important;
}}

div[data-testid="stMetricValue"] {{
    color: #5eead4 !important;
}}

.stButton > button {{
    border-radius: 12px;
    border: 1px solid #2dd4bf;
    background: linear-gradient(100deg, #0f766e, #2563eb);
    color: white;
    font-weight: 700;
    padding: 10px 22px;
}}

.stButton > button:hover {{
    border-color: #99f6e4;
    color: white;
}}

.stTabs [data-baseweb="tab"] {{
    color: #cbd5e1;
    font-weight: 700;
}}

.stTabs [aria-selected="true"] {{
    color: #5eead4 !important;
}}

div[data-testid="stAlert"] {{
    border-radius: 14px;
}}

footer {{
    visibility: hidden;
}}
</style>
""", unsafe_allow_html=True)

# ---------- HEADER ----------

st.markdown("""
<div class="hero">
    <div class="eyebrow">AI • NEUROIMAGING • RESEARCH</div>
    <h1>🧠 NeuroPath</h1>
    <p>
        Exploring MRI-based Alzheimer's progression prediction
        with 3D Deep Learning.
    </p>
    <p class="small-note">
        OASIS-2 dataset · 3D-CNN · Bidirectional GRU
    </p>
</div>
""", unsafe_allow_html=True)

st.warning(
    "Research prototype only. This application does not diagnose "
    "Alzheimer's disease and must not guide medical decisions."
)

# ---------- MODEL ----------

@st.cache_resource
def load_models():
    models = []

    for checkpoint in CHECKPOINTS:
        model = CNN3DBRNN()
        state = torch.load(
            checkpoint,
            map_location="cpu",
            weights_only=True
        )
        model.load_state_dict(state)
        model.eval()
        models.append(model)

    return models


def predict_sequence(volumes):
    volumes = np.asarray(volumes, dtype=np.float32)

    if volumes.ndim == 3:
        volumes = volumes[np.newaxis, ...]

    if volumes.ndim != 4:
        raise ValueError("Invalid MRI sequence dimensions.")

    if volumes.shape[1:] != (136, 136, 136):
        raise ValueError(f"Unexpected MRI shape: {volumes.shape}")

    if not np.isfinite(volumes).all():
        raise ValueError("MRI contains invalid values.")

    x = torch.from_numpy(volumes.copy())[None, :, None]
    models = load_models()
    probabilities = []

    with torch.no_grad():
        for model in models:
            probability = torch.sigmoid(model(x)).item()
            probabilities.append(probability)

    return probabilities


# ---------- RAW MRI PREPROCESSING ----------

@st.cache_data(show_spinner=False)
def preprocess_original_scan(scan_id):
    header = RAW_ROOT / scan_id / "RAW" / "mpr-1.nifti.hdr"

    if not header.exists():
        raise FileNotFoundError(f"Original MRI not found: {scan_id}")

    volume, affine = load_nifti(header)
    volume, zooms = to_ras(volume, affine)
    volume = resample(volume, zooms, 2.0)
    volume = normalise_and_crop(volume, 136)

    return volume.astype(np.float32)


def show_prediction(probabilities):
    average = float(np.mean(probabilities))

    st.markdown("### Experimental model results")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric("Model 1", f"{probabilities[0]:.1%}")

    with c2:
        st.metric("Model 2", f"{probabilities[1]:.1%}")

    with c3:
        st.metric("Average score", f"{average:.1%}")

    st.progress(average)

    st.markdown("### التفسير بالتونسي")

    st.markdown(f"""
    <div class="arabic">
        البرنامج عطى نسبة تقديرية قدرها {average:.1%}
        حسب الحسابات متاعو.
        <br>
        النسبة هاذي مجرّد نتيجة من البرنامج،
        موش تشخيص طبي، وما تثبتش اللي الشخص عندو المرض
        ولا اللي ما عندوش.
        <br>
        الطبيب هو اللي يقيّم الحالة ويعطي التشخيص الصحيح.
    </div>
    """, unsafe_allow_html=True)

    st.caption(
        "The 50% threshold is experimental and has not been "
        "clinically validated. The score is not a medical probability."
    )


# ---------- TABS ----------

tab1, tab2, tab3 = st.tabs([
    "🔬 Analyse original MRI",
    "📊 Validation results",
    "📁 Upload preprocessed MRI"
])

# ---------- TAB 1: ORIGINAL MRI ----------

with tab1:
    st.subheader("Analyse an original OASIS-2 MRI")
    st.write(
        "Select a subject and one or more MRI visits. "
        "The application will load and preprocess the original scans."
    )

    if not MANIFEST.exists():
        st.error("The OASIS-2 progression manifest was not found.")
    else:
        manifest = pd.read_csv(MANIFEST)

        subjects = sorted(manifest["subject_id"].astype(str).unique())

        selected_subject = st.selectbox(
            "Choose an OASIS-2 subject",
            subjects,
            key="raw_subject"
        )

        subject_rows = manifest[
            manifest["subject_id"].astype(str) == selected_subject
        ].copy()

        if "sequence_index" in subject_rows.columns:
            subject_rows = subject_rows.sort_values("sequence_index")
        else:
            subject_rows = subject_rows.sort_values("scan_date")

        visit_options = {
            f"{row['image_path'].split('/')[-1]}": row
            for _, row in subject_rows.iterrows()
        }

        selected_visits = st.multiselect(
            "Choose MRI visits",
            list(visit_options.keys()),
            default=list(visit_options.keys())
        )

        st.caption(
            f"{len(subject_rows)} available visit(s) for this subject."
        )

        if st.button("Analyse selected MRI visits", type="primary"):
            if not selected_visits:
                st.error("Please select at least one MRI visit.")
            else:
                try:
                    volumes = []

                    with st.spinner(
                        "Loading original MRI files and preprocessing..."
                    ):
                        for visit in selected_visits:
                            row = visit_options[visit]
                            scan_id = Path(
                                str(row["image_path"])
                            ).stem

                            volume = preprocess_original_scan(scan_id)
                            volumes.append(volume)

                    st.success(
                        f"{len(volumes)} MRI visit(s) processed successfully."
                    )

                    st.markdown("### MRI preview")

                    preview = volumes[-1]
                    middle = preview.shape[0] // 2

                    st.image(
                        preview[middle, :, :],
                        caption="Central MRI slice — preprocessed",
                        clamp=True,
                        width=380
                    )

                    with st.spinner("Running the trained models..."):
                        probabilities = predict_sequence(volumes)

                    show_prediction(probabilities)

                    st.info(
                        "Both cross-validation models are used here. "
                        "This is an exploratory prediction, not an "
                        "independent validation result."
                    )

                except Exception as error:
                    st.error(f"Could not analyse the MRI: {error}")


# ---------- TAB 2: VALIDATION ----------

with tab2:
    st.subheader("Existing out-of-fold validation results")

    if not PREDICTIONS.exists():
        st.error("The predictions.csv file was not found.")
    else:
        predictions = pd.read_csv(PREDICTIONS)

        required = {
            "subject_id", "fold", "actual", "probability", "predicted"
        }

        if not required.issubset(predictions.columns):
            st.error("Unexpected predictions file format.")
        else:
            subjects = sorted(
                predictions["subject_id"].astype(str).unique()
            )

            selected = st.selectbox(
                "Select a validation subject",
                subjects,
                key="validation_subject"
            )

            result = predictions[
                predictions["subject_id"].astype(str) == selected
            ].iloc[0]

            c1, c2, c3 = st.columns(3)

            with c1:
                st.metric("Actual label", int(result["actual"]))

            with c2:
                st.metric("Predicted label", int(result["predicted"]))

            with c3:
                st.metric(
                    "Model score",
                    f"{float(result['probability']):.1%}"
                )

            st.write(f"**Subject:** {selected}")
            st.write(f"**Held-out fold:** {int(result['fold'])}")

            st.info(
                "This is the recorded out-of-fold result. "
                "The subject was excluded from training of the "
                "model that produced this prediction."
            )

            st.caption(
                "Label 0 = stable; label 1 = progression, "
                "according to the project's experimental target."
            )


# ---------- TAB 3: UPLOAD ----------

with tab3:
    st.subheader("Upload a preprocessed MRI")
    st.write(
        "Upload a `.npy` file with shape (136, 136, 136), "
        "or a sequence with shape (visits, 136, 136, 136)."
    )

    uploaded = st.file_uploader(
        "Choose a preprocessed MRI",
        type=["npy"]
    )

    if uploaded is not None:
        try:
            volume = np.load(
                BytesIO(uploaded.getvalue()),
                allow_pickle=False
            )

            st.write("MRI shape:", volume.shape)

            if st.button("Run uploaded MRI prediction"):
                with st.spinner("Running models..."):
                    probabilities = predict_sequence(volume)

                show_prediction(probabilities)

        except Exception as error:
            st.error(f"Could not read this MRI: {error}")


# ---------- FOOTER ----------

st.divider()

st.markdown("""
<div style="text-align:center; padding:15px;">
    <div style="color:#5eead4; font-weight:800; letter-spacing:2px;">
        NEUROPATH
    </div>
    <div style="color:#a5b4c8; font-size:12px;">
        Academic research prototype · OASIS-2 · PyTorch
    </div>
</div>
""", unsafe_allow_html=True)
