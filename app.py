import streamlit as st
from PIL import Image
import google.generativeai as genai
import io
import os
import numpy as np

# ---------------- Streamlit Config ----------------
st.set_page_config(
    page_title="AI Image Analyzer + Chatbot Pro",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 AI Vision + Chatbot using Gemini 2.5 Flash")

# ---------------- Load API Key ----------------
api_key = os.environ.get("GOOGLE_API_KEY")
if not api_key:
    st.error("❌ GOOGLE_API_KEY not found! Set it in env variables.")
    st.stop()

genai.configure(api_key=api_key)
model = genai.GenerativeModel("gemini-2.5-flash")

# ---------------- Sidebar Navigation ----------------
st.sidebar.title("🔍 Select Mode")
mode = st.sidebar.radio("Choose:", [
    "Image Analyzer",
    "Chatbot Assistant"
])

language = st.sidebar.selectbox(
    "Response language",
    ["English", "Hindi", "Spanish", "French"]
)

lang_instruction = {
    "English": "Respond in clear English.",
    "Hindi": "पूरे उत्तर आसान हिंदी में दें।",
    "Spanish": "Responde en español sencillo.",
    "French": "Répondez en français simple."
}[language]


# =================================================================
# ⭐ CHATBOT MODE
# =================================================================
if mode == "Chatbot Assistant":
    st.header("💬 AI Chatbot Assistant")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Display History
    for role, msg in st.session_state.chat_history:
        if role == "user":
            st.markdown(f"👤 **You:** {msg}")
        else:
            st.markdown(f"🤖 **Gemini:** {msg}")

    user_input = st.text_input("Message:", placeholder="Ask me anything...")

    if st.button("Send") and user_input.strip():
        st.session_state.chat_history.append(("user", user_input))
        prompt = f"""
{lang_instruction}
User says: {user_input}
Respond conversationally and helpful.
"""
        try:
            response = model.generate_content(prompt)
            bot_reply = response.text if hasattr(response, "text") else "⚠️ No reply from Gemini"
        except Exception as e:
            bot_reply = f"Error: {e}"

        st.session_state.chat_history.append(("bot", bot_reply))
        st.rerun()


# =================================================================
# ⭐ IMAGE ANALYZER MODE (Original + Updated Features Stay Here)
# =================================================================
else:
    st.header("🧠 Image Analyzer Pro")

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
        "Caption Style (for Captions Mode)",
        ["Short", "Medium", "Long"]
    )

    # ----- Similarity hash for image compare -----
    def image_to_ahash(image, hash_size=8):
        img = image.convert("L").resize((hash_size, hash_size))
        pixels = np.array(img, dtype=np.float32)
        avg = pixels.mean()
        return (pixels > avg).astype(int).flatten()

    def similarity_score(img1, img2):
        h1 = image_to_ahash(img1)
        h2 = image_to_ahash(img2)
        dist = np.sum(h1 != h2)
        max_bits = h1.size
        return round((1.0 - dist / max_bits) * 100, 2)

    # Build Prompt for each mode
    def build_prompt(base_prompt):
        task_map = {
            "Detailed Analysis": "Describe objects, scene, context, emotions, etc.",
            "Extract Text (OCR)": "Extract all visible readable text. Maintain line breaks.",
            "Generate Captions": {
                "Short": "1 sentence caption only.",
                "Medium": "2-3 sentence caption.",
                "Long": "Detailed paragraph caption."
            }.get(caption_style, "Short caption."),
            "Detect Objects": "List objects + approximate location (top-left, center, etc).",
            "Safety Check": "Mark if safe, possibly unsafe, or unsafe with reason."
        }
        return f"""
{lang_instruction}

Task: {task_map.get(analysis_mode)}

User prompt: {base_prompt}
""".strip()

    # Gemini call
    def gemini_image(image, prompt):
        img_bytes = io.BytesIO()
        image.save(img_bytes, format="PNG")
        img_bytes.seek(0)
        content = [{"parts":[{"text":prompt},{"mime_type":"image/png","data":img_bytes.getvalue()}]}]
        res = model.generate_content(content)
        return res.text if hasattr(res, "text") else "⚠️ No response."

    uploaded = st.file_uploader("📤 Upload Images", type=["png","jpg","jpeg"], accept_multiple_files=True)

    if 'history' not in st.session_state:
        st.session_state.history = []

    if uploaded:
        for idx, file in enumerate(uploaded):
            image = Image.open(file)
            st.image(image, caption=file.name, use_container_width=True)

            default_prompt = {
                "Detailed Analysis": "Describe this image",
                "Extract Text (OCR)": "Extract text",
                "Generate Captions": "Create caption",
                "Detect Objects": "Which objects exist?",
                "Safety Check": "Is the image safe?"
            }[analysis_mode]

            prompt = st.text_input(f"Prompt for {file.name}", default_prompt, key=f"p{idx}")

            if st.button(f"Analyze {file.name}", key=f"btn{idx}"):
                with st.spinner("Processing..."):
                    reply = gemini_image(image, build_prompt(prompt))
                st.write(reply)

                st.session_state.history.append({
                    "name":file.name,"mode":analysis_mode,"response":reply
                })
                st.download_button("⬇ Download",
                    reply, file_name=f"{file.name}.txt")

    # =================== COMPARISON ===================
    st.markdown("----")
    st.subheader("🔄 Compare Two Images")

    col1, col2 = st.columns(2)
    img1 = col1.file_uploader("Image A", type=["jpg","jpeg","png"], key="A")
    img2 = col2.file_uploader("Image B", type=["jpg","jpeg","png"], key="B")

    if img1 and img2 and st.button("Compare"):
        imA, imB = Image.open(img1), Image.open(img2)
        s = similarity_score(imA, imB)
        st.write(f"Similarity: **{s}%**")

        prompt = f"""
Compare these images. Explain similarities/differences.
{lang_instruction}
"""
        try:
            content = [{"parts":[{"text":prompt}]}]
            res = model.generate_content(content)
            st.write(res.text if hasattr(res, "text") else "")
        except:
            st.error("Comparison error!")

    # =================== HISTORY ===================
    if st.session_state.history:
        st.subheader("🕘 History")
        for h in st.session_state.history[::-1]:
            st.markdown(f"**{h['name']}** — {h['mode']}")
            st.write(h['response'])
            st.markdown("---")

