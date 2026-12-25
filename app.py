import json
from pathlib import Path
from datetime import datetime

import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

# ========================
# Page Config & Styling
# ========================
st.set_page_config(
    page_title="PlantCare AI | Disease Classifier",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1b4332 0%, #2d6a4f 60%, #40916c 100%);
        padding: 1.6rem 2rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 24px rgba(27, 67, 50, 0.18);
    }
    .main-header h1 {
        margin: 0;
        font-size: 2rem;
        font-weight: 700;
        color: white;
    }
    .main-header p {
        margin: 0.4rem 0 0 0;
        font-size: 1rem;
        color: #d8f3dc;
    }
    .result-card {
        background: #f8faf9;
        border: 1px solid #d8e5de;
        border-left: 6px solid #2d6a4f;
        border-radius: 12px;
        padding: 1.2rem 1.4rem;
        margin-bottom: 1rem;
    }
    .result-card-healthy {
        background: #f0fdf4;
        border: 1px solid #bbf7d0;
        border-left: 6px solid #16a34a;
        border-radius: 12px;
        padding: 1.2rem 1.4rem;
        margin-bottom: 1rem;
    }
    .result-card-warn {
        background: #fffbeb;
        border: 1px solid #fde68a;
        border-left: 6px solid #d97706;
        border-radius: 12px;
        padding: 1.2rem 1.4rem;
        margin-bottom: 1rem;
    }
    .badge {
        display: inline-block;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }
    .badge-ok { background: #dcfce7; color: #166534; }
    .badge-disease { background: #fee2e2; color: #991b1b; }
    .badge-warn { background: #fef3c7; color: #92400e; }
    .small-muted { color: #52796f; font-size: 0.88rem; }
</style>
""", unsafe_allow_html=True)

# ========================
# Model Metrics (from test evaluation)
# ========================
MODEL_INFO = {
    "resnet18": {
        "label": "ResNet18 (Transfer Learning) — Recommended",
        "file": "resnet18_best.pt",
        "accuracy": 0.8850,
        "macro_f1": 0.8703,
        "precision": 0.8888,
        "recall": 0.8572,
    },
    "cnn": {
        "label": "Custom CNN",
        "file": "cnn_best.pt",
        "accuracy": 0.7255,
        "macro_f1": 0.6446,
        "precision": 0.6895,
        "recall": 0.6563,
    },
    "ann": {
        "label": "ANN (Baseline MLP)",
        "file": "ann_best.pt",
        "accuracy": 0.6705,
        "macro_f1": 0.5725,
        "precision": 0.5913,
        "recall": 0.5922,
    },
}

CKPT_DIR = Path("checkpoints")
LABEL_MAP_PATH = CKPT_DIR / "label_map.json"


def format_class_name(raw_name: str) -> tuple[str, str, bool]:
    """تحويل اسم الفولدر إلى (اسم النبات، اسم الحالة/المرض، هل هو سليم؟)"""
    cleaned = raw_name.replace("___", " - ").replace("__", " ").replace("_", " ").strip()
    is_healthy = "healthy" in raw_name.lower()
    if " - " in cleaned:
        plant, cond = cleaned.split(" - ", 1)
    else:
        parts = cleaned.split(" ", 1)
        plant = parts[0]
        cond = parts[1] if len(parts) > 1 else "Unknown"
    return plant.strip(), cond.strip().title(), is_healthy


@st.cache_data
def load_label_map() -> dict[int, str]:
    if not LABEL_MAP_PATH.exists():
        return {}
    raw_map = json.loads(LABEL_MAP_PATH.read_text(encoding="utf-8"))
    if not isinstance(raw_map, dict) or not raw_map:
        return {}
    first_k, first_v = next(iter(raw_map.items()))
    if isinstance(first_v, int):
        return {int(v): str(k) for k, v in raw_map.items()}
    return {int(k): str(v) for k, v in raw_map.items()}


def build_model_from_src(model_name: str, num_classes: int):
    """يحاول استيراد المعمارية من src/models.py لضمان التطابق التام مع التدريب."""
    try:
        from src import models as project_models
        if hasattr(project_models, "build_model"):
            return project_models.build_model(model_name, num_classes=num_classes)
        if hasattr(project_models, "get_model"):
            return project_models.get_model(model_name, num_classes=num_classes)
    except Exception:
        pass

    # Fallback خاص بـ ResNet18 فقط لو اسم الدالة مختلف في src/models.py
    if model_name == "resnet18":
        m = models.resnet18(weights=None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    return None


@st.cache_resource
def load_trained_model(model_name: str, num_classes: int):
    weights_path = CKPT_DIR / MODEL_INFO[model_name]["file"]
    if not weights_path.exists():
        return None, f"الملف غير موجود: {weights_path}"

    model = build_model_from_src(model_name, num_classes)
    if model is None:
        return None, (
            f"تعذّر بناء معمارية `{model_name}` تلقائيًا. "
            "استخدم `resnet18` أو تأكد من اسم دالة البناء في `src/models.py`."
        )

    state = torch.load(weights_path, map_location="cpu")
    if isinstance(state, dict):
        if "model_state_dict" in state:
            state = state["model_state_dict"]
        elif "state_dict" in state:
            state = state["state_dict"]

    model.load_state_dict(state, strict=False)
    model.eval()
    return model, None


# ========================
# Sidebar
# ========================
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    selected_model = st.selectbox(
        "Choose Model",
        options=list(MODEL_INFO.keys()),
        format_func=lambda k: MODEL_INFO[k]["label"],
        index=0,
    )
    confidence_threshold = st.slider(
        "Confidence Warning Threshold",
        min_value=0.30,
        max_value=0.95,
        value=0.60,
        step=0.05,
        help="يظهر تنبيه إذا كانت ثقة الموديل أقل من هذه القيمة.",
    )
    top_k = st.slider("Top-K Predictions", min_value=2, max_value=5, value=3)

    st.divider()
    st.markdown("### 📊 Test Set Performance")
    info = MODEL_INFO[selected_model]
    st.metric("Accuracy", f"{info['accuracy']*100:.2f}%")
    st.metric("Macro F1", f"{info['macro_f1']*100:.2f}%")
    st.caption(f"Precision: {info['precision']*100:.2f}% | Recall: {info['recall']*100:.2f}%")

    st.divider()
    st.caption("Dataset: PlantVillage (15 Classes, 20,638 Images)")
    st.caption("Device: CPU Inference")

# ========================
# Header
# ========================
st.markdown("""
<div class="main-header">
    <h1>🌿 Plant Disease Classification</h1>
    <p>Upload a leaf image to detect plant diseases using Deep Learning (ResNet18, CNN, ANN).</p>
</div>
""", unsafe_allow_html=True)

# ========================
# Init Session State
# ========================
if "history" not in st.session_state:
    st.session_state.history = []

idx_to_class = load_label_map()
num_classes = len(idx_to_class) if idx_to_class else 15

# ========================
# Main Tabs
# ========================
tab_predict, tab_compare, tab_history = st.tabs([
    "🔍 Diagnose Leaf",
    "📈 Model Comparison",
    "🕒 Session History",
])

with tab_predict:
    col_upload, col_result = st.columns([1, 1.15], gap="large")

    with col_upload:
        st.subheader("1. Upload Leaf Image")
        uploaded_file = st.file_uploader(
            "Supported formats: JPG, JPEG, PNG",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed",
        )
        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption=f"{uploaded_file.name} ({image.size[0]}×{image.size[1]})", use_container_width=True)
        else:
            st.info("ارفع صورة ورقة نبات (طماطم، بطاطس، أو فلفل) لبدء التشخيص.")

    with col_result:
        st.subheader("2. Diagnosis & Confidence")
        if uploaded_file is not None:
            model, err = load_trained_model(selected_model, num_classes)
            if err:
                st.error(err)
            else:
                transform = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                ])
                x = transform(image).unsqueeze(0)

                with st.spinner("Analyzing leaf image..."):
                    with torch.no_grad():
                        logits = model(x)
                        probs = torch.softmax(logits, dim=1)[0]
                        top_probs, top_idxs = torch.topk(probs, k=min(top_k, num_classes))

                best_prob = top_probs[0].item()
                best_idx = top_idxs[0].item()
                raw_label = idx_to_class.get(best_idx, f"Class_{best_idx}")
                plant, condition, is_healthy = format_class_name(raw_label)

                if best_prob < confidence_threshold:
                    card_cls, badge_cls, badge_txt = "result-card-warn", "badge-warn", "Low Confidence"
                elif is_healthy:
                    card_cls, badge_cls, badge_txt = "result-card-healthy", "badge-ok", "Healthy Leaf"
                else:
                    card_cls, badge_cls, badge_txt = "result-card", "badge-disease", "Disease Detected"

                st.markdown(f"""
                <div class="{card_cls}">
                    <span class="badge {badge_cls}">{badge_txt}</span>
                    <h2 style="margin: 0.2rem 0; color: #1b4332;">{plant} — {condition}</h2>
                    <p class="small-muted" style="margin: 0;">
                        Confidence: <strong>{best_prob*100:.2f}%</strong> &nbsp;|&nbsp;
                        Model: <strong>{selected_model.upper()}</strong>
                    </p>
                </div>
                """, unsafe_allow_html=True)

                if best_prob < confidence_threshold:
                    st.warning(
                        f"نسبة الثقة ({best_prob*100:.1f}%) أقل من الحد المحدد ({confidence_threshold*100:.0f}%). "
                        "يفضّل تجربة صورة أوضح وبإضاءة متوازنة."
                    )

                st.markdown(f"#### Top-{top_k} Predictions")
                chart_rows = []
                for p, idx in zip(top_probs.tolist(), top_idxs.tolist()):
                    r_name = idx_to_class.get(idx, f"Class_{idx}")
                    pl, cond, _ = format_class_name(r_name)
                    chart_rows.append({"Prediction": f"{pl} ({cond})", "Probability (%)": round(p * 100, 2)})

                df_chart = pd.DataFrame(chart_rows).set_index("Prediction")
                st.bar_chart(df_chart, color="#2d6a4f")

                # Save to session history (avoid duplicate immediate reruns)
                entry_key = f"{uploaded_file.name}_{selected_model}_{best_idx}"
                if st.session_state.get("last_entry_key") != entry_key:
                    st.session_state.history.insert(0, {
                        "Time": datetime.now().strftime("%H:%M:%S"),
                        "File": uploaded_file.name,
                        "Model": selected_model.upper(),
                        "Plant": plant,
                        "Condition": condition,
                        "Confidence": f"{best_prob*100:.2f}%",
                    })
                    st.session_state["last_entry_key"] = entry_key
        else:
            st.caption("النتائج والرسم البياني سيظهران هنا بعد رفع الصورة.")

with tab_compare:
    st.subheader("Models Evaluation Summary (Test Set)")
    comp_df = pd.DataFrame([
        {
            "Model": k.upper(),
            "Accuracy": v["accuracy"],
            "Macro F1": v["macro_f1"],
            "Macro Precision": v["precision"],
            "Macro Recall": v["recall"],
        }
        for k, v in MODEL_INFO.items()
    ])
    st.dataframe(
        comp_df.style.format({
            "Accuracy": "{:.4f}",
            "Macro F1": "{:.4f}",
            "Macro Precision": "{:.4f}",
            "Macro Recall": "{:.4f}",
        }),
        use_container_width=True,
        hide_index=True,
    )
    st.bar_chart(comp_df.set_index("Model")[["Accuracy", "Macro F1"]], color=["#2d6a4f", "#74c69d"])
    st.info(
        "**Limitations:** تم التدريب على صور PlantVillage (خلفية أغلبها منظمة)، "
        "لذلك قد يختلف الأداء على صور الموبايل الملتقطة في إضاءة قوية أو خلفيات مزدحمة."
    )

with tab_history:
    st.subheader("Recent Predictions in This Session")
    if st.session_state.history:
        st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True, hide_index=True)
        if st.button("Clear History"):
            st.session_state.history = []
            st.session_state.pop("last_entry_key", None)
            st.rerun()
    else:
        st.info("لا توجد فحوصات مسجلة في هذه الجلسة حتى الآن.")
