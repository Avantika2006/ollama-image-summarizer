"""Image Summarizer: upload an image and a local Ollama vision model describes it."""

import io

import ollama
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_SIDE = 1024  # longest image side (pixels) sent to the model; smaller = faster

# One prompt per output style. The model gets the image plus this text.
PROMPTS = {
    "Short summary": "Summarize this image in 2-3 sentences.",
    "Detailed description": (
        "Describe this image in detail: the main subject, background, "
        "colors, any visible text, and the overall mood."
    ),
    "Key points": "List the 5 most important things in this image as bullet points.",
}


def get_vision_models():
    """Return the names of installed Ollama models that can read images."""
    models = []
    for m in ollama.list().models:
        if "vision" in (ollama.show(m.model).capabilities or []):
            models.append(m.model)
    return models


def prepare_image(uploaded_file):
    """Open the upload, shrink it if large, and return it as JPEG bytes."""
    img = Image.open(uploaded_file)
    img = ImageOps.exif_transpose(img)  # fix sideways phone photos
    img.thumbnail((MAX_SIDE, MAX_SIDE))  # resize in place, keeps aspect ratio
    buffer = io.BytesIO()
    img.convert("RGB").save(buffer, format="JPEG", quality=90)  # RGB: JPEG has no transparency
    return img, buffer.getvalue()


def stream_answer(model, prompt, image_bytes):
    """Ask the model about the image and yield the answer piece by piece."""
    stream = ollama.chat(
        model=model,
        messages=[
            # System message: rules for every answer. Stops chat-style endings like
            # "Would you like more detail?" since this app has no follow-up box.
            {"role": "system", "content": "Answer directly. Do not ask follow-up questions or offer further help."},
            {"role": "user", "content": prompt, "images": [image_bytes]},
        ],
        stream=True,
    )
    for chunk in stream:
        yield chunk.message.content


st.title("Image Summarizer")
st.caption("Runs locally with an Ollama vision model. Your image never leaves your computer.")

# 1. Find vision models (this also checks that Ollama is running).
try:
    vision_models = get_vision_models()
except ConnectionError:
    st.error("Can't reach Ollama. Start the Ollama app (or run `ollama serve`) and refresh this page.")
    st.stop()

if not vision_models:
    st.error("No vision model installed. Run `ollama pull gemma3:4b` in a terminal, then refresh.")
    st.stop()

# 2. Settings: which model and which output style.
model = st.selectbox("Model", vision_models)
style = st.radio("Output style", list(PROMPTS), horizontal=True)

# 3. Upload and preview the image.
uploaded = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg", "webp"])
if uploaded is None:
    st.stop()

try:
    preview, image_bytes = prepare_image(uploaded)
except (UnidentifiedImageError, OSError):
    st.error("That file isn't a valid image. Please upload a PNG, JPG or WEBP file.")
    st.stop()

st.image(preview, caption=f"{uploaded.name} (sent at {preview.width}×{preview.height})")

# 4. Generate the answer and stream it onto the page as it arrives.
if st.button("Generate", type="primary"):
    try:
        with st.spinner("Thinking... (the first run loads the model and can take a while)"):
            # Not st.write_stream: it imports pandas, which Windows Smart App Control can block.
            placeholder = st.empty()
            answer = ""
            for piece in stream_answer(model, PROMPTS[style], image_bytes):
                answer += piece
                placeholder.markdown(answer)
    except ConnectionError:
        st.error("Lost connection to Ollama. Is it still running?")
    except ollama.ResponseError as e:
        st.error(f"Ollama error: {e.error}")
