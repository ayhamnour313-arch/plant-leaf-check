import json
import logging
from html import escape
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps


APP_DIR = Path(__file__).resolve().parent
LEAF_PROMPTS = (
    "a close-up photo of a plant leaf with visible veins",
    "a photo of a healthy plant leaf",
    "a close-up photo of a diseased plant leaf with spots",
    "a photo of a single green or yellow leaf isolated on a plain background",
    "a close-up photo of leaves growing on a garden plant",
)
OTHER_PROMPTS = (
    "a selfie photo of a person",
    "a close-up portrait of a human face",
    "a photo of a hand or part of a person's body",
    "a photo of an animal or a pet",
    "a photo of an object indoors",
    "a photo of a room or furniture",
    "a photo of a vehicle or a building",
    "a photo of food or fruit",
    "a photo of a flower close up",
    "a photo of an outdoor landscape",
    "a photo of grass or a lawn",
    "a screenshot, text document, or graphic pattern",
    "a blurry photo with no clear subject",
)


@st.cache_resource(show_spinner=False)
def load_leaf_check():
    from huggingface_hub import hf_hub_download
    from onnxruntime import InferenceSession, SessionOptions
    from tokenizers import Tokenizer

    repo = "Xenova/mobileclip_s0"
    revision = "20c6e4f26ad3f7f7e9cde13c4f9bb54852dd42c6"
    tokenizer = Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json", revision=revision))
    tokenizer.enable_padding(length=77, pad_id=0, pad_token="!")
    encoded = tokenizer.encode_batch(list(LEAF_PROMPTS + OTHER_PROMPTS))

    options = SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.enable_cpu_mem_arena = False

    text_weights = hf_hub_download(repo, "onnx/text_model_quantized.onnx", revision=revision)
    text = InferenceSession(text_weights, sess_options=options, providers=["CPUExecutionProvider"])
    token_ids = np.asarray([item.ids for item in encoded], dtype=np.int64)
    inputs = {
        "input_ids": token_ids,
        "attention_mask": np.asarray([item.attention_mask for item in encoded], dtype=np.int64),
        "position_ids": np.broadcast_to(np.arange(77, dtype=np.int64), token_ids.shape),
    }
    embeddings = text.run(["text_embeds"], {item.name: inputs[item.name] for item in text.get_inputs()})[0]
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
    del text

    vision_weights = hf_hub_download(repo, "onnx/vision_model.onnx", revision=revision)
    vision = InferenceSession(vision_weights, sess_options=options, providers=["CPUExecutionProvider"])
    return vision, embeddings


def looks_like_leaf(photo, vision, embeddings):
    crop = ImageOps.fit(photo, (256, 256), method=Image.Resampling.BILINEAR)
    pixels = np.asarray(crop, dtype=np.float32).transpose(2, 0, 1)[None, ...] / 255.0
    vector = vision.run(["image_embeds"], {"pixel_values": pixels})[0][0]
    scores = embeddings @ (vector / np.linalg.norm(vector))
    leaf_score = float(scores[:len(LEAF_PROMPTS)].max())
    other_score = float(scores[len(LEAF_PROMPTS):].max())
    return leaf_score >= 0.16 and leaf_score - other_score >= 0.015


@st.cache_resource
def load_model():
    from tensorflow import keras

    return keras.models.load_model(APP_DIR / "plant_leaf.keras", compile=False)


def classify(photo, model, labels):
    import tensorflow as tf

    pixels = tf.image.resize(np.asarray(photo), model.input_shape[1:3])
    scores = model(pixels[None, ...], training=False).numpy()[0]
    best = np.argsort(scores)[-3:][::-1]
    return [(labels[i][0], labels[i][1], float(scores[i])) for i in best]


st.set_page_config(page_title="فحص أوراق النباتات", page_icon="🍃", layout="centered")
st.html('''
<style>
    .leaf-intro, .leaf-output { direction: rtl; }
    .leaf-intro {
        background: #17392b; color: #fff; border-radius: 1rem;
        padding: clamp(1.25rem, 5vw, 2rem); margin-bottom: .75rem;
    }
    .leaf-intro h1 { color: #fff; font-size: clamp(1.5rem, 5vw, 2.25rem); margin: 0; }
    .leaf-intro p { color: #dfede0; margin: .5rem 0 0; }
    .leaf-output ol { list-style: none; padding: 0; }
    .leaf-output li {
        display: flex; align-items: center; justify-content: space-between;
        gap: .75rem; padding: .75rem 1rem; margin-bottom: .5rem;
        border: 1px solid #d4e0d4; border-radius: .75rem;
        background: #fff; color: #17392b; overflow-wrap: anywhere;
    }
    .leaf-output li:first-child { background: #e9f4e9; }
    .leaf-output li strong, .leaf-output li bdi { color: #17392b; font-weight: 700; }
    .leaf-output li small { display: block; color: #456053; margin-top: .25rem; }
    .leaf-output bdi { white-space: nowrap; font-variant-numeric: tabular-nums; }
</style>
<header class="leaf-intro" lang="ar">
    <h1>فحص أوراق النباتات</h1>
    <p>صوّر ورقة واحدة بوضوح أو اختَر صورة من المعرض.</p>
</header>
''')

source = st.radio("مصدر الصورة", ("المعرض", "الكاميرا"), horizontal=True)
if source == "الكاميرا":
    upload = st.camera_input("صوّر الورقة")
else:
    upload = st.file_uploader("اختَر صورة الورقة", type=("jpg", "jpeg", "png"), max_upload_size=15)

if upload is None:
    st.stop()

try:
    with Image.open(upload) as original:
        if original.width * original.height > 24_000_000:
            st.error("حجم الصورة كبير. جرّب صورة أصغر.")
            st.stop()
        photo = ImageOps.exif_transpose(original).convert("RGB")
except (OSError, Image.DecompressionBombError):
    st.error("ما قدرنا نقرأ الصورة. جرّب ملف JPG أو PNG.")
    st.stop()

preview = photo.copy()
preview.thumbnail((540, 360))
st.image(preview, caption="صورة الورقة")

if st.button("افحص الصورة", type="primary", width="stretch"):
    with st.spinner("عم نفحص الصورة…"):
        try:
            is_leaf = looks_like_leaf(photo, *load_leaf_check())
        except Exception:
            logging.exception("Leaf verification failed")
            st.error("تعذّر تشغيل فحص الورقة. جرّب مرة ثانية بعد شوي.")
            st.stop()

        if not is_leaf:
            st.warning("ارفع صورة ورقة نبات")
            st.stop()

        labels = json.loads((APP_DIR / "classes_ar.json").read_text(encoding="utf-8"))
        matches = classify(photo, load_model(), labels)

    cards = []
    for plant, condition, score in matches:
        cards.append(
            f"<li><div><strong>{escape(condition)}</strong>"
            f"<small>{escape(plant)}</small></div><bdi>{score:.1%}</bdi></li>"
        )
    st.html('<section class="leaf-output" lang="ar"><h2>أقرب النتائج</h2><ol>'
            + "".join(cards) + "</ol></section>")
