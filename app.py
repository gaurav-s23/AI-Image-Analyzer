import streamlit as st
from PIL import Image
import google.generativeai as genai
from dotenv import load_dotenv
import io
import os

# ---------------- Streamlit Config ----------------
st.set_page_config(
    page_title="AI Image Analyzer",
    page_icon="📸",
    layout="centered"
)
st.title("🧠 AI Image Analyzer (Gemini 2.5 Flash - v0.8.5)")

# ---------------- Load API Key ----------------
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    st.error("❌ Google API key not found! Add it to your .env file as GOOGLE_API_KEY.")
else:
    # Configure Gemini
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel("gemini-2.5-flash")

    # ---------------- Multiple Image Upload ----------------
    uploaded_files = st.file_uploader(
        "📤 Upload images (you can select multiple)",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True
    )

    # Initialize session history
    if 'history' not in st.session_state:
        st.session_state.history = []

    # Loop through uploaded images
    for uploaded_file in uploaded_files:
        image = Image.open(uploaded_file)
        st.image(image, caption=f"🖼️ {uploaded_file.name}", use_container_width=True)

        prompt = st.text_input(
            f"💬 Ask something about {uploaded_file.name}:",
            "Describe this image in detail",
            key=uploaded_file.name
        )

        if st.button(f"🔍 Analyze {uploaded_file.name}"):
            with st.spinner(f"Analyzing {uploaded_file.name}... Please wait ⏳"):
                try:
                    # Convert image to bytes
                    image_bytes = io.BytesIO()
                    image.save(image_bytes, format=image.format)
                    image_bytes.seek(0)

                    # Correct content format for 0.8.5
                    content = [
                        {
                            "parts": [
                                {"text": prompt},  # Text part
                                {"mime_type": "image/png", "data": image_bytes.getvalue()}  # Image part
                            ]
                        }
                    ]

                    response = model.generate_content(content)
                    result_text = response.text

                    # Display result
                    st.subheader(f"🧠 Gemini Analysis Result for {uploaded_file.name}")
                    st.write(result_text)

                    # Add to session history
                    st.session_state.history.append({
                        "image": uploaded_file.name,
                        "prompt": prompt,
                        "response": result_text
                    })

                    # Download button
                    st.download_button(
                        label=f"💾 Download Result for {uploaded_file.name}",
                        data=result_text,
                        file_name=f"{uploaded_file.name}_analysis.txt",
                        mime="text/plain"
                    )

                except Exception as e:
                    st.error(f"⚠️ Error: {e}")

    # ---------------- Display History ----------------
    if st.session_state.history:
        st.subheader("🕘 Analysis History")
        for h in st.session_state.history[::-1]:
            st.markdown(f"**Image:** {h['image']}")
            st.markdown(f"**Prompt:** {h['prompt']}")
            st.markdown(f"**Response:** {h['response']}")
            st.markdown("---")
