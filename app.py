import streamlit as st
from PIL import Image
import google.generativeai as genai
from dotenv import load_dotenv
import io
import os

# ---------------- Streamlit Config ----------------
st.set_page_config(page_title="AI Image Analyzer", page_icon="📸", layout="centered")
st.title("🧠 AI Image Analyzer (Gemini 2.5 Flash - v0.8.5)")

# ---------------- Load API Key ----------------
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    st.error("❌ Google API key not found! Add it to your .env file as GOOGLE_API_KEY.")
else:
    genai.configure(api_key=api_key)

    model = genai.GenerativeModel("gemini-2.5-flash")

    uploaded_file = st.file_uploader("📤 Upload an image", type=["jpg", "jpeg", "png"])
    if uploaded_file:
        image = Image.open(uploaded_file)
        st.image(image, caption="🖼️ Uploaded Image", use_container_width=True)

        prompt = st.text_input("💬 Ask something about this image:", "Describe this image in detail")

        if st.button("🔍 Analyze"):
            with st.spinner("Analyzing image... Please wait ⏳"):
                try:
                    # Convert image to bytes
                    image_bytes = io.BytesIO()
                    image.save(image_bytes, format=image.format)
                    image_bytes.seek(0)

                    # ✅ Correct content format for 0.8.5
                    content = [
                        {
                            "parts": [
                                {"text": prompt},  # Text part
                                {"mime_type": "image/png", "data": image_bytes.getvalue()}  # Image part
                            ]
                        }
                    ]

                    response = model.generate_content(content)

                    st.subheader("🧠 Gemini Analysis Result")
                    st.write(response.text)

                except Exception as e:
                    st.error(f"⚠️ Error: {e}")
