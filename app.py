import io
import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml
from src.models import build_model
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

st.set_page_config(
    page_title="PlantCare AI | Disease Classifier",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .main-header {
            background: linear-gradient(135deg, #1b4332 0%, #2d6a4f 60%, #40916c 100%);
            padding: 1.5rem 2rem;
            border-radius: 16px;
            color: #ffffff;
            margin-bottom: 1.25rem;
            box-shadow: 0 8px 24px rgba(27, 67, 50, 0.16);
        }
        .main-header h1 { margin: 0; font-size: 1.9rem; font-weight: 700; }
        .main-header p { margin: 0.35rem 0 0 0; color: #d8f3dc; font-size: 0.98rem; }
        .kpi-card {
            background: #f8faf9;
            border: 1px solid #d8e5de;
            border-left: 5px solid #2d6a4f;
            border-radius: 12px;
            padding: 0.9rem 1.1rem;
        }
        .status-ok { border-left-color: #16a34a; background: #f0fdf4; }
        .status-warn { border-left-color: #d97706; background: #fffbeb; }
        .status-err { border-left-color: #dc2626; background: #fef2f2; }
    </style>
    """,
    unsafe_allow_html=True,
)

CKPT_DIR = Path("checkpoints")
LABEL_MAP_PATH = CKPT_DIR / "label_map.json"
METRICS_DIR = Path("outputs/metrics")
PLOTS_DIR = Path("outputs/plots")

FALLBACK_MODELS = {
    "resnet18": {"label": "ResNet18 (Transfer Learning)", "file": "resnet18_best.pt"},
    "cnn": {"label": "Custom CNN", "file": "cnn_best.pt"},
    "ann": {"label": "ANN (Baseline MLP)", "file": "ann_best.pt"},
}


def format_class_name(raw_name: str) -> tuple[str, str, bool]:
    cleaned = raw_name.replace("___", " - ").replace("__", " ").replace("_", " ").strip()
    is_healthy = "healthy" in raw_name.lower()
    if " - " in cleaned:
        plant, condition = cleaned.split(" - ", 1)
        return plant.strip(), condition.strip(), is_healthy
    return cleaned, ("Healthy" if is_healthy else "Disease"), is_healthy


@st.cache_data
def load_label_map() -> dict[int, str]:
    if LABEL_MAP_PATH.exists():
        raw = json.loads(LABEL_MAP_PATH.read_text(encoding="utf-8"))
        # يدعم {label: idx} أو {idx: label}
        first_val = next(iter(raw.values()), None)
        if isinstance(first_val, int):
            return {int(idx): name for name, idx in raw.items()}
        return {int(k): v for k, v in raw.items()}
    return {i: f"Class_{i}" for i in range(15)}


@st.cache_data
def load_comparison_metrics() -> pd.DataFrame:
    csv_path = METRICS_DIR / "comparison_summary.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        if "model" in df.columns:
            return df.set_index("model")
        return df
    return pd.DataFrame()


@st.cache_data
def load_history(model_key: str) -> pd.DataFrame:
    path = METRICS_DIR / f"{model_key}_history.json"
    if not path.exists():
        return pd.DataFrame()
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return pd.DataFrame(data)
    if isinstance(data, dict):
        return pd.DataFrame(data)
    return pd.DataFrame()


@st.cache_resource
def load_model(model_key: str, num_classes: int, device_str: str):
    ckpt_path = CKPT_DIR / FALLBACK_MODELS[model_key]["file"]
    if not ckpt_path.exists():
        return None, f"Checkpoint ??? ?????: {ckpt_path}"

    cfg_path = Path("configs/config.yaml")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    default_img_size = int(cfg.get("image_size", 224))

    device = torch.device(device_str)
    payload = torch.load(ckpt_path, map_location=device)
    state_dict = payload.get("model_state_dict", payload) if isinstance(payload, dict) else payload
    ckpt_classes = int(payload.get("num_classes", num_classes)) if isinstance(payload, dict) else num_classes
    ckpt_img_size = int(payload.get("image_size", default_img_size)) if isinstance(payload, dict) else default_img_size

    if ckpt_classes != num_classes:
        return None, f"??? ????? ??? ??????: checkpoint={ckpt_classes}, label_map={num_classes}"

    model = build_model(
        model_name=model_key,
        image_size=ckpt_img_size,
        num_classes=ckpt_classes,
        freeze_backbone=False,
    )
    try:
        model.load_state_dict(state_dict, strict=True)
    except Exception as exc:
        return None, f"???? ????? ??????? (strict=True): {exc}"

    model.to(device)
    model.eval()
    return model, None


def preprocess_image(img: Image.Image, image_size: int = 224) -> torch.Tensor:
    tfm = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return tfm(img.convert("RGB")).unsqueeze(0)


label_map = load_label_map()
num_classes = len(label_map)
metrics_df = load_comparison_metrics()

if "scan_history" not in st.session_state:
    st.session_state.scan_history = []

# Sidebar
with st.sidebar:
    st.header("⚙️ إعدادات التشغيل")
    device_options = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    device_str = st.selectbox("Device", device_options, index=0)

    selected_model = st.selectbox(
        "Model Architecture",
        options=list(FALLBACK_MODELS.keys()),
        format_func=lambda k: FALLBACK_MODELS[k]["label"],
        index=0,
    )
    confidence_threshold = st.slider("تنبيه انخفاض الثقة (%)", 30, 95, 70, step=5)

    st.divider()
    st.caption("حالة ملفات المشروع:")
    for k, meta in FALLBACK_MODELS.items():
        exists = (CKPT_DIR / meta["file"]).exists()
        st.write(f"{'✅' if exists else '⚠️'} `{meta['file']}`")
    st.write(f"{'✅' if LABEL_MAP_PATH.exists() else '⚠️'} `label_map.json` ({num_classes} classes)")

# Header
st.markdown(
    """
    <div class="main-header">
        <h1>🌿 PlantCare AI — Leaf Disease Dashboard</h1>
        <p>PlantVillage (15 classes · 20,624 MD5-deduplicated images) · Frozen BatchNorm-safe inference & evaluation</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Top KPIs from real CSV when available
k1, k2, k3, k4 = st.columns(4)
if not metrics_df.empty and "resnet18" in metrics_df.index:
    r = metrics_df.loc["resnet18"]
    k1.metric("ResNet18 Accuracy", f"{float(r['accuracy']):.4f}")
    k2.metric("ResNet18 Macro F1", f"{float(r['macro_f1']):.4f}")
    k3.metric("Weighted F1", f"{float(r['weighted_f1']):.4f}")
    k4.metric("Macro Recall", f"{float(r['macro_recall']):.4f}")
else:
    k1.metric("Classes", str(num_classes))
    k2.metric("Dataset Size", "20,624")
    k3.metric("Deduplication", "MD5 (-14)")
    k4.metric("Active Model", selected_model.upper())

tab_infer, tab_eval, tab_audit = st.tabs(["🔬 Live Inference", "📊 Model Benchmarks", "🛡️ Data & Pipeline Audit"])

with tab_infer:
    col_up, col_res = st.columns([1, 1.25], gap="large")
    with col_up:
        uploaded = st.file_uploader("ارفع صورة ورقة نبات", type=["jpg", "jpeg", "png", "webp"])
        if uploaded is not None:
            image = Image.open(uploaded)
            st.image(image, caption=f"Uploaded: {uploaded.name}", use_container_width=True)

    with col_res:
        if uploaded is None:
            st.info("ارفع صورة ورقة نبات من اليسار لعرض التنبؤ، توزيع Top-5، وحالة الثقة.")
        else:
            model, err = load_model(selected_model, num_classes, device_str)
            if err:
                st.warning(f"{err}. درّب الموديل محليًا عبر `python -m src.train --model {selected_model}`.")
            else:
                tensor = preprocess_image(image).to(torch.device(device_str))
                with torch.no_grad():
                    logits = model(tensor)
                    probs = torch.softmax(logits, dim=-1).squeeze(0).cpu()

                top_probs, top_idxs = torch.topk(probs, k=min(5, probs.numel()))
                best_idx = int(top_idxs[0].item())
                best_prob = float(top_probs[0].item()) * 100.0
                raw_label = label_map.get(best_idx, f"Class_{best_idx}")
                plant, condition, is_healthy = format_class_name(raw_label)

                status_cls = "status-ok" if is_healthy else ("status-warn" if best_prob < confidence_threshold else "status-err")
                st.markdown(
                    f"""
                    <div class="kpi-card {status_cls}">
                        <div style="font-size:0.85rem;color:#475569;">Prediction ({selected_model.upper()})</div>
                        <div style="font-size:1.35rem;font-weight:700;margin:0.15rem 0;">{plant} — {condition}</div>
                        <div style="font-size:0.95rem;">Confidence: <b>{best_prob:.2f}%</b></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if best_prob < confidence_threshold:
                    st.warning(f"الثقة أقل من الحد المحدد ({confidence_threshold}%). يُنصح بمراجعة صورة أوضح أو فحص الفئات المتقاربة.")

                chart_df = pd.DataFrame(
                    {
                        "Class": [label_map.get(int(i.item()), f"Class_{int(i.item())}") for i in top_idxs],
                        "Probability (%)": [round(float(p.item()) * 100.0, 2) for p in top_probs],
                    }
                ).set_index("Class")
                st.bar_chart(chart_df, height=240)

                if st.button("حفظ في سجل الجلسة", use_container_width=True):
                    st.session_state.scan_history.append(
                        {
                            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "file": uploaded.name,
                            "model": selected_model,
                            "prediction": raw_label,
                            "confidence_%": round(best_prob, 2),
                        }
                    )
                    st.success("تمت الإضافة إلى سجل الجلسة.")

    if st.session_state.scan_history:
        st.divider()
        st.subheader("🗂️ سجل الفحوصات في الجلسة الحالية")
        hist_df = pd.DataFrame(st.session_state.scan_history)
        st.dataframe(hist_df, use_container_width=True)
        buf = io.StringIO()
        hist_df.to_csv(buf, index=False)
        st.download_button("تحميل السجل CSV", buf.getvalue(), file_name="inference_log.csv", mime="text/csv")

with tab_eval:
    if metrics_df.empty:
        st.info("لا يوجد `outputs/metrics/comparison_summary.csv`. شغّل `python -m src.evaluate --models ann cnn resnet18`.")
    else:
        st.subheader("Test Set Comparison")
        st.dataframe(metrics_df.style.format("{:.4f}"), use_container_width=True)

    hist_df = load_history(selected_model)
    if not hist_df.empty:
        st.subheader(f"Training History — {selected_model.upper()}")
        numeric_cols = [c for c in ["train_loss", "val_loss", "val_acc", "val_macro_f1"] if c in hist_df.columns]
        if numeric_cols:
            st.line_chart(hist_df[numeric_cols], height=260)

    cm_path = PLOTS_DIR / f"{selected_model}_confusion_matrix.png"
    if cm_path.exists():
        st.subheader(f"Confusion Matrix — {selected_model.upper()}")
        st.image(str(cm_path), use_container_width=True)

with tab_audit:
    st.markdown(
        """
        - **Dataset:** PlantVillage (15 classes, **20,624** images after removing **14** exact MD5 duplicates).
        - **Leakage Prevention:** Deduplication performed before stratified train/val/test split in `src/split_data.py`.
        - **Transfer Learning Integrity:** Frozen BatchNorm layers kept in `eval()` mode during training; `num_classes` synced with `checkpoints/label_map.json`.
        - **Repository Hygiene:** Large checkpoints (`*.pt`) and raw images stay ignored locally.
        """
    )
