import os
import uuid
import streamlit as st
import numpy as np
import cv2
from PIL import Image
import pytesseract
from dotenv import load_dotenv

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI


load_dotenv()

st.set_page_config(
    page_title="Solved",
    layout="centered",
    page_icon="🖼"
)

st.title("Solved 🖼")
st.caption("Ask questions or upload images — answers appear below")

if "chats" not in st.session_state:
    st.session_state.chats = {}

if "active_chat" not in st.session_state:
    chat_id = str(uuid.uuid4())
    st.session_state.active_chat = chat_id
    st.session_state.chats[chat_id] = {
        "title": "New chat",
        "messages": []
    }

st.sidebar.title("💬 Chats")


if st.sidebar.button("➕ New Chat"):
    chat_id = str(uuid.uuid4())
    st.session_state.chats[chat_id] = {
        "title": "New Chat",
        "messages": []
    }
    st.session_state.active_chat = chat_id
    st.rerun()


for chat_id, chat in st.session_state.chats.items():
    if st.sidebar.button(chat["title"], key=chat_id):
        st.session_state.active_chat = chat_id
        st.rerun()

if os.name == "nt":
    pytesseract.pytesseract.tesseract_cmd = (
        r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    )

def extract_text_from_image(uploaded_image):
    try:
        pil_image = Image.open(uploaded_image).convert("RGB")
        img_cv = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
        gray = cv2.medianBlur(gray, 3)
        thresh = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )[1]
        return pytesseract.image_to_string(thresh).strip()
    except:
        return ""

llm = ChatOpenAI(temperature=0)

def generate_title(question: str) -> str:
    prompt = f"Give a very short chat title (max 4 words) for this:\n{question}"
    response = llm.invoke([HumanMessage(content=prompt)])
    return response.content.strip().replace('"', "")


active_chat = st.session_state.chats[st.session_state.active_chat]

for msg in active_chat["messages"]:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

uploaded_image = st.file_uploader(
    "Upload an image (optional)",
    type=["jpg", "jpeg", "png"]
)

prompt = st.chat_input("Type your question and press Enter...")

if prompt or uploaded_image:
    if prompt and prompt.strip():
        question = prompt.strip()
    elif uploaded_image:
        question = extract_text_from_image(uploaded_image)
        if not question:
            st.warning("No readable text found in the image.")
            st.stop()
    else:
        st.stop()

    active_chat["messages"].append({
        "role": "user",
        "content": question
    })

    if active_chat["title"] == "New Chat":
        active_chat["title"] = generate_title(question)

    with st.spinner("Solving..."):
        response = llm.invoke([HumanMessage(content=question)])
        answer = response.content

    active_chat["messages"].append({
        "role": "assistant",
        "content": answer
    })

    st.rerun()

if "popup_answer" not in st.session_state:
    st.session_state.popup_answer = None

with st.expander("Ask specific questions on a pop-up page"):

    question = st.text_input("Type a question", key="expander_input")

    if st.button("Send", key="expander_send") and question.strip():
        with st.spinner("Solving..."):
            response = llm.invoke([HumanMessage(content=question)])
            st.session_state.popup_answer = response.content   # save only inside pop-up
        st.rerun()

    if st.session_state.popup_answer:
        st.write("### Answer:")
        st.write(st.session_state.popup_answer)
