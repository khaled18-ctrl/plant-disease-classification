import json
from pathlib import Path
import numpy as np
from PIL import Image
import streamlit as st
import torch
from torchvision import transforms

from src.models import build_model

st.set_page_config(page_title="Plant Disease Classifier", page_icon="🌱", layout="centered")
st.title("🌱 Plant Disease Classification")
st.caption("مقارنة موديلات PyTorch (ANN / Custom CNN / ResNet18) على PlantVillage")

label_map_path = Path("checkpoints/label_map.json")
if not label_map_path.exists():
    st.error("ملف checkpoints/label_map.json غير موجود. شغّل src/split_data.py أولًا.")
    st.stop()

with open(label_map_path, "r", encoding="utf-8") as f:
    label_map = json.load(f)
idx_to_label = {int(v): k for k, v in label_map.items()}

ckpt_dir = Path("checkpoints")
available_models = [m for m in ["resnet18", "cnn", "ann"] if (ckpt_dir / f"{m}_best.pt").exists()]

if not available_models:
    st.warning("لا توجد Checkpoints مدربة بعد داخل مجلد checkpoints/.")
    st.stop()

selected_model = st.selectbox("اختر الموديل", available_models)
uploaded_file = st.file_uploader("ارفع صورة ورقة نبات", type=["jpg", "jpeg", "png", "webp"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="الصورة المرفوعة", use_container_width=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = ckpt_dir / f"{selected_model}_best.pt"
    ckpt = torch.load(ckpt_path, map_location=device)

    img_size = ckpt.get("image_size", 224)
    num_classes = ckpt.get("num_classes", len(idx_to_label))

    model = build_model(
        model_name=selected_model,
        image_size=img_size,
        num_classes=num_classes,
        freeze_backbone=False,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    tensor = tf(image).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1).squeeze(0).cpu().numpy()

    top_k = np.argsort(probs)[::-1][:3]
    st.subheader("أعلى 3 توقعات")
    for rank, idx in enumerate(top_k, start=1):
        st.write(f"{rank}. **{idx_to_label[int(idx)]}** — `{probs[idx]*100:.2f}%`")
