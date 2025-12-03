import streamlit as st
from PIL import Image
import google.generativeai as genai
import io
import os
import numpy as np

# ---------------- Streamlit Config ----------------
st.set_page_config(
    page_title="AI Image Analyzer Pro",
    page_icon="📸",
    layout="centered"
)

st.title("🧠 AI Image Analyzer Pro (Gemini 2.5 Flash)")

# ---------------- Load API Key (Azure + Local Both) ----------------
api_key = os.environ.get("GOOGLE_API_KEY")

if not api_key:
    st.error("❌ Google API key not found! Set GOOGLE_API_KEY in environment variables (Azure Configuration / local env).")
    st.stop()

# Configure Gemini
genai.configure(api_key=api_key)
model = genai.GenerativeModel("gemini-2.5-flash")

# ---------------- Sidebar Controls ----------------
st.sidebar.header("⚙️ Global Settings")

analysis_mode = st.sidebar.selectbox(
    "Select analysis mode",
    [
        "Detailed Analysis",
        "Extract Text (OCR)",
        "Generate Captions",
        "Detect Objects",
        "Safety Check"
    ]
)

caption_style = st.sidebar.selectbox(
    "Caption style (for Generate Captions mode)",
    ["Short", "Medium", "Long"]
)

language = st.sidebar.selectbox(
    "Response language",
    ["English", "Hindi", "Spanish", "French"]
)

st.sidebar.markdown("---")
st.sidebar.subheader("🖼️ Image Compare Mode")
compare_enabled = st.sidebar.checkbox("Enable image comparison")

# ---------------- Helper: Build Prompt ----------------
def build_prompt(base_prompt: str, mode: str, caption_style: str, language: str) -> str:
    lang_instruction = {
        "English": "Respond in clear English.",
        "Hindi": "उत्तर पूरी तरह से सरल हिंदी में दें।",
        "Spanish": "Responde completamente en español sencillo.",
        "French": "Répondez entièrement en français simple."
    }.get(language, "Respond in clear English.")

    if mode == "Detailed Analysis":
        task = (
            "Give a detailed analysis of the image. "
            "Describe objects, scene, context, emotions, and any notable details. "
            "Be structured and easy to read."
        )
    elif mode == "Extract Text (OCR)":
        task = (
            "Extract all readable text from the image. "
            "Preserve line breaks as much as possible. "
            "If no text is present, clearly say that."
        )
    elif mode == "Generate Captions":
        size_map = {
            "Short": "Write a very short punchy caption (max 1 sentence).",
            "Medium": "Write a medium-length social media caption (2–3 sentences).",
            "Long": "Write a detailed descriptive caption (1 short paragraph)."
        }
        task = size_map.get(caption_style, size_map["Medium"])
    elif mode == "Detect Objects":
        task = (
            "List all major objects visible in the image. "
            "For each object, mention its name and approximate position like top-left, center, bottom-right etc. "
            "Return in a readable bullet list."
        )
    elif mode == "Safety Check":
        task = (
            "Check if this image contains any NSFW, violent, hateful, or unsafe content. "
            "Reply with: Overall rating (Safe / Possibly Unsafe / Unsafe) and a short explanation."
        )
    else:
        task = "Analyze this image in detail."

    final_prompt = f"""
{lang_instruction}

User prompt: {base_prompt}

Your task:
{task}
"""
    return final_prompt.strip()

# ---------------- Helper: Call Gemini with Image ----------------
def call_gemini_image(image: Image.Image, prompt: str) -> str:
    # Convert image to bytes (PNG)
    image_bytes = io.BytesIO()
    image.save(image_bytes, format="PNG")
    image_bytes.seek(0)

    content = [
        {
            "parts": [
                {"text": prompt},
                {
                    "mime_type": "image/png",
                    "data": image_bytes.getvalue()
                }
            ]
        }
    ]

    response = model.generate_content(content)
    # Some SDK versions use .text, some use .candidates[0].content.parts
    if hasattr(response, "text") and response.text:
        return response.text
    try:
        return response.candidates[0].content.parts[0].text
    except Exception:
        return "⚠️ Unable to read response text from Gemini."

# ---------------- Helper: Image Similarity (Average Hash) ----------------
def image_to_ahash(image: Image.Image, hash_size: int = 8) -> np.ndarray:
    img = image.convert("L").resize((hash_size, hash_size))
    pixels = np.array(img, dtype=np.float32)
    avg = pixels.mean()
    return (pixels > avg).astype(int).flatten()

def similarity_score(img1: Image.Image, img2: Image.Image) -> float:
    h1 = image_to_ahash(img1)
    h2 = image_to_ahash(img2)
    if h1.shape != h2.shape:
        return 0.0
    dist = np.sum(h1 != h2)
    max_bits = h1.size
    similarity = (1.0 - dist / max_bits) * 100.0
    return round(float(similarity), 2)

# ---------------- Multiple Image Upload ----------------
uploaded_files = st.file_uploader(
    "📤 Upload images (you can select multiple)",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True
)

# Initialize session history
if 'history' not in st.session_state:
    st.session_state.history = []

# ---------------- Per-Image Processing ----------------
if uploaded_files:
    for idx, uploaded_file in enumerate(uploaded_files):
        st.markdown("---")
        st.subheader(f"🖼️ {uploaded_file.name}")

        image = Image.open(uploaded_file)
        st.image(image, caption=f"Preview: {uploaded_file.name}", use_container_width=True)

        default_prompt = {
            "Detailed Analysis": "Describe this image in detail.",
            "Extract Text (OCR)": "Extract all readable text from this image.",
            "Generate Captions": "Generate a caption for this image.",
            "Detect Objects": "Detect and list all main objects in this image.",
            "Safety Check": "Check if this image is safe or not."
        }.get(analysis_mode, "Describe this image in detail.")

        prompt = st.text_input(
            f"💬 Custom prompt for {uploaded_file.name}:",
            value=default_prompt,
            key=f"prompt_{uploaded_file.name}_{idx}"
        )

        if st.button(f"🔍 Run {analysis_mode} on {uploaded_file.name}",
                     key=f"analyze_{uploaded_file.name}_{idx}"):
            with st.spinner(f"Analyzing {uploaded_file.name}... Please wait ⏳"):
                try:
                    final_prompt = build_prompt(prompt, analysis_mode, caption_style, language)
                    result_text = call_gemini_image(image, final_prompt)

                    st.subheader(f"🧠 {analysis_mode} Result for {uploaded_file.name}")
                    st.write(result_text)

                    # Add to session history
                    st.session_state.history.append({
                        "image": uploaded_file.name,
                        "mode": analysis_mode,
                        "language": language,
                        "prompt": prompt,
                        "response": result_text
                    })

                    # Download button
                    st.download_button(
                        label=f"💾 Download Result for {uploaded_file.name}",
                        data=result_text,
                        file_name=f"{uploaded_file.name}_{analysis_mode.replace(' ', '_')}.txt",
                        mime="text/plain",
                        key=f"download_{uploaded_file.name}_{idx}"
                    )

                except Exception as e:
                    st.error(f"⚠️ Error: {e}")

# ---------------- Image Comparison Section ----------------
if compare_enabled:
    st.markdown("---")
    st.header("🧮 Image Comparison")

    col1, col2 = st.columns(2)
    with col1:
        compare_file_1 = st.file_uploader(
            "Image A",
            type=["jpg", "jpeg", "png"],
            key="compare_a"
        )
    with col2:
        compare_file_2 = st.file_uploader(
            "Image B",
            type=["jpg", "jpeg", "png"],
            key="compare_b"
        )

    if compare_file_1 and compare_file_2:
        img_a = Image.open(compare_file_1)
        img_b = Image.open(compare_file_2)

        c1, c2 = st.columns(2)
        with c1:
            st.image(img_a, caption=f"Image A: {compare_file_1.name}", use_container_width=True)
        with c2:
            st.image(img_b, caption=f"Image B: {compare_file_2.name}", use_container_width=True)

        if st.button("🔍 Compare Images (Similarity + AI Analysis)", key="compare_btn"):
            with st.spinner("Comparing images... ⏳"):
                try:
                    sim = similarity_score(img_a, img_b)
                    st.subheader("📊 Similarity Score")
                    st.write(f"Estimated visual similarity: **{sim}%**")

                    compare_prompt = f"""
Compare these two images in detail.
Explain similarities and differences in terms of content, style, colors, and layout.
Also mention if they likely show the same scene or object or not.

Respond in {language}.
""".strip()

                    # Send both images to Gemini
                    img_a_bytes = io.BytesIO()
                    img_a.save(img_a_bytes, format="PNG")
                    img_a_bytes.seek(0)

                    img_b_bytes = io.BytesIO()
                    img_b.save(img_b_bytes, format="PNG")
                    img_b_bytes.seek(0)

                    content = [
                        {
                            "parts": [
                                {"text": compare_prompt},
                                {"mime_type": "image/png", "data": img_a_bytes.getvalue()},
                                {"mime_type": "image/png", "data": img_b_bytes.getvalue()}
                            ]
                        }
                    ]

                    response = model.generate_content(content)
                    if hasattr(response, "text") and response.text:
                        analysis_text = response.text
                    else:
                        try:
                            analysis_text = response.candidates[0].content.parts[0].text
                        except Exception:
                            analysis_text = "⚠️ Unable to read comparison result from Gemini."

                    st.subheader("🧠 AI Comparison Result")
                    st.write(analysis_text)

                except Exception as e:
                    st.error(f"⚠️ Error during comparison: {e}")
    else:
        st.info("Upload both Image A and Image B to compare.")

# ---------------- Display History ----------------
if st.session_state.history:
    st.markdown("---")
    st.subheader("🕘 Analysis History")

    for h in st.session_state.history[::-1]:
        st.markdown(f"**Image:** {h['image']}")
        st.markdown(f"**Mode:** {h['mode']}")
        st.markdown(f"**Language:** {h['language']}")
        st.markdown(f"**Prompt:** {h['prompt']}")
        st.markdown(f"**Response:** {h['response']}")
        st.markdown("---")


