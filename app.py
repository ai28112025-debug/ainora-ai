# ============================================================
# Nova AI — Multimodal Chatbot
# Features: Text Chat | Image Generation | Voice (Whisper)
# APIs: Groq (text + voice) | Hugging Face (image gen)
# ============================================================

import streamlit as st
import requests
import base64
import os
import io
import time
from PIL import Image
from groq import Groq
from dotenv import load_dotenv

# ─────────────────────────────────────────────
# 1. LOAD API KEYS
# ─────────────────────────────────────────────
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
HF_API_KEY   = os.getenv("HF_API_KEY")

# Initialize Groq client (used for text + voice)
client = Groq(api_key=GROQ_API_KEY)

# ─────────────────────────────────────────────
# 2. CONSTANTS
# ─────────────────────────────────────────────

# Text chat model (fast, free on Groq)
TEXT_MODEL = "llama-3.3-70b-versatile"

# Image generation model (free on Hugging Face)
IMAGE_MODEL_URL = "https://api-inference.huggingface.co/models/stabilityai/stable-diffusion-2-1"

# Voice transcription model (Whisper on Groq — free)
WHISPER_MODEL = "whisper-large-v3"

# ─────────────────────────────────────────────
# 3. PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="AINORA",
    page_icon="🌙",
    layout="centered"
)

# ─────────────────────────────────────────────
# 4. CUSTOM CSS — makes it look modern
# ─────────────────────────────────────────────
st.markdown("""
<style>
    /* ── DARK MODE ── */
    [data-theme="dark"] .stApp,
    .stApp {
        background-color: #0f0f1a;
    }

    [data-theme="dark"] .user-bubble {
        background: #2d2dff22;
        border: 1px solid #2d2dff66;
        border-radius: 16px 16px 4px 16px;
        padding: 12px 16px;
        margin: 8px 0;
        color: #e0e0ff;
        text-align: right;
    }

    [data-theme="dark"] .ai-bubble {
        background: #1a1a2e;
        border: 1px solid #444466;
        border-radius: 16px 16px 16px 4px;
        padding: 12px 16px;
        margin: 8px 0;
        color: #e0e0e0;
    }

    /* ── LIGHT MODE ── */
    [data-theme="light"] .stApp {
        background-color: #ffffff;
    }

    [data-theme="light"] .user-bubble {
        background: #ededff;
        border: 1px solid #2d2dff44;
        border-radius: 16px 16px 4px 16px;
        padding: 12px 16px;
        margin: 8px 0;
        color: #1a1a2e;
        text-align: right;
    }

    [data-theme="light"] .ai-bubble {
        background: #f4f4fb;
        border: 1px solid #ccccdd;
        border-radius: 16px 16px 16px 4px;
        padding: 12px 16px;
        margin: 8px 0;
        color: #111122;
    }

    /* ── SHARED (both modes) ── */
    .stTabs [data-baseweb="tab"] {
        font-size: 16px;
        padding: 10px 24px;
    }

    .stButton > button {
        background: linear-gradient(135deg, #2d2dff, #8800ff);
        color: white;
        border: none;
        border-radius: 8px;
        font-size: 15px;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# 5. HEADER
# ─────────────────────────────────────────────
st.markdown("# 🌙 AINORA")
st.markdown("*AI · Intuition · Nature · Oracle · Radiance · Awakening*")
st.divider()

# ─────────────────────────────────────────────
# 6. API KEY CHECK
# ─────────────────────────────────────────────
if not GROQ_API_KEY:
    st.error("❌ GROQ_API_KEY missing from .env file")
    st.stop()

if not HF_API_KEY:
    st.warning("⚠️ HF_API_KEY missing — Image Generation will not work")

# ─────────────────────────────────────────────
# 7. THREE TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["💬 Text Chat", "🎨 Image Generation", "🎙️ Voice"])


# ═══════════════════════════════════════════
# TAB 1 — TEXT CHAT
# ═══════════════════════════════════════════
with tab1:
    st.subheader("💬 Chat with AI")

    # Initialize chat history in session state
    # session_state = memory that persists while browser tab is open
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # ── Display existing chat history as bubbles
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.markdown(
                f'<div class="user-bubble">👤 {msg["content"]}</div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f'<div class="ai-bubble">🤖 {msg["content"]}</div>',
                unsafe_allow_html=True
            )

    # ── Input box at bottom
    user_input = st.chat_input("Ask me anything...")

    if user_input:
        # Add user message to history
        st.session_state.messages.append({
            "role": "user",
            "content": user_input
        })

        # Show user bubble immediately
        st.markdown(
            f'<div class="user-bubble">👤 {user_input}</div>',
            unsafe_allow_html=True
        )

        # Call Groq API with full conversation history
        # We send all previous messages so AI remembers context
        with st.spinner("🤖 Thinking..."):
            try:
                response = client.chat.completions.create(
                    model=TEXT_MODEL,
                    messages=st.session_state.messages,
                    max_tokens=1024,
                    temperature=0.7,
                )
                ai_reply = response.choices[0].message.content

            except Exception as e:
                ai_reply = f"❌ Error: {str(e)}"

        # Add AI reply to history
        st.session_state.messages.append({
            "role": "assistant",
            "content": ai_reply
        })

        # Show AI bubble
        st.markdown(
            f'<div class="ai-bubble">🤖 {ai_reply}</div>',
            unsafe_allow_html=True
        )

    # ── Clear chat button
    if st.session_state.messages:
        if st.button("🗑️ Clear Chat", key="clear_chat"):
            st.session_state.messages = []
            st.rerun()


# ═══════════════════════════════════════════
# TAB 2 — IMAGE GENERATION
# ═══════════════════════════════════════════
with tab2:
    st.subheader("🎨 Image Generation")
    st.caption("Powered by Pollinations AI — Free, no API key needed")

    img_prompt = st.text_area(
        "Describe the image you want:",
        placeholder="e.g. A futuristic city at night, neon lights, cinematic, 4K",
        height=100,
        key="img_prompt"
    )

    with st.expander("💡 Tips for better images"):
        st.markdown("""
        - Add a **style**: `digital art`, `oil painting`, `photorealistic`
        - Add **lighting**: `golden hour`, `dramatic lighting`, `soft glow`
        - Add **quality words**: `4K`, `highly detailed`, `sharp focus`

        **Example:** `A lone wolf on a snowy mountain, moonlight, digital art, 4K`
        """)

    gen_btn = st.button("🚀 Generate Image", use_container_width=True, key="gen_btn")

    if gen_btn:
        if not img_prompt.strip():
            st.warning("⚠️ Please enter a prompt.")
        else:
            with st.spinner("🎨 Generating your image..."):
                try:
                    import urllib.parse

                    encoded_prompt = urllib.parse.quote(img_prompt)
                    image_url = f"https://image.pollinations.ai/prompt/{encoded_prompt}?width=512&height=512&nologo=true"

                    response = requests.get(image_url, timeout=60)

                    if response.status_code == 200:
                        image = Image.open(io.BytesIO(response.content))
                        st.success("✅ Image generated!")
                        st.image(image, caption=img_prompt, use_column_width=True)

                        buf = io.BytesIO()
                        image.save(buf, format="PNG")
                        buf.seek(0)
                        st.download_button(
                            "⬇️ Download Image",
                            data=buf,
                            file_name="ainora_image.png",
                            mime="image/png",
                            use_container_width=True
                        )
                    else:
                        st.error(f"❌ Error: {response.status_code}")

                except requests.exceptions.Timeout:
                    st.error("⏱️ Timed out. Try again.")
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")


# ═══════════════════════════════════════════
# TAB 3 — VOICE (Upload → Transcribe → Reply)
# ═══════════════════════════════════════════
with tab3:
    st.subheader("🎙️ Voice Assistant")
    st.markdown("Upload an audio file → AI **transcribes** it → AI **replies** in text")
    st.caption("Powered by Whisper (Groq) — supports MP3, MP4, WAV, M4A, WebM")

    # Audio file uploader
    audio_file = st.file_uploader(
        "Upload your voice message:",
        type=["mp3", "mp4", "wav", "m4a", "webm", "ogg"],
        key="audio_upload"
    )

    if audio_file:
        # Show audio player so user can hear their own recording
        st.audio(audio_file, format="audio/wav")
        st.caption(f"📁 File: {audio_file.name} | Size: {round(audio_file.size/1024, 1)} KB")

        transcribe_btn = st.button("🎯 Transcribe + Get AI Reply", use_container_width=True, key="transcribe_btn")

        if transcribe_btn:
            with st.spinner("🎙️ Transcribing your audio with Whisper..."):
                try:
                    # Groq Whisper needs the file as a tuple: (filename, bytes, content_type)
                    audio_bytes = audio_file.read()

                    transcription = client.audio.transcriptions.create(
                        model=WHISPER_MODEL,
                        file=(audio_file.name, audio_bytes, audio_file.type),
                    )

                    transcript_text = transcription.text

                except Exception as e:
                    transcript_text = None
                    st.error(f"❌ Transcription failed: {str(e)}")

            if transcript_text:
                # Show what Whisper heard
                st.success("✅ Transcription complete!")
                st.markdown("**📝 You said:**")
                st.info(transcript_text)

                # Now send transcript to Llama for a reply
                with st.spinner("🤖 AI is thinking of a reply..."):
                    try:
                        reply_response = client.chat.completions.create(
                            model=TEXT_MODEL,
                            messages=[
                                {
                                    "role": "system",
                                    "content": "You are a helpful voice assistant. The user has spoken to you. Reply conversationally and concisely."
                                },
                                {
                                    "role": "user",
                                    "content": transcript_text
                                }
                            ],
                            max_tokens=512,
                            temperature=0.7,
                        )
                        ai_voice_reply = reply_response.choices[0].message.content

                    except Exception as e:
                        ai_voice_reply = f"❌ Reply error: {str(e)}"

                st.markdown("**🤖 AI Reply:**")
                st.markdown(
                    f'<div class="ai-bubble">🤖 {ai_voice_reply}</div>',
                    unsafe_allow_html=True
                )

    else:
        # Instructions when no file uploaded
        st.markdown("""
        **How to use:**
        1. Record a voice note on your phone (Voice Memos / WhatsApp audio)
        2. Send it to your PC
        3. Upload it here
        4. AI transcribes + replies!

        > 📱 **Quick tip:** On your phone, record a WhatsApp voice note → save to files → upload here
        """)


# ─────────────────────────────────────────────
# 8. FOOTER
# ─────────────────────────────────────────────
st.divider()
st.caption("🌙 AINORA · Built with Python + Streamlit + Groq + Hugging Face")