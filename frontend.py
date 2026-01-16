import streamlit as st
import requests

st.set_page_config(page_title="LangGraph Agent UI", layout="centered")
st.title("AI Chatbot Agents")
st.write("Create and Interact with the AI Agents!")

# ---------------- UI ----------------
system_prompt = st.text_area(
    "Define your AI Agent:",
    height=70,
    placeholder="Type your system prompt here..."
)

MODEL_NAMES_GROQ = ["llama-3.3-70b-versatile"]
MODEL_NAMES_OPENAI = ["gpt-4o-mini"]

provider = st.radio("Select Provider:", ("Groq", "OpenAI"))

if provider == "Groq":
    selected_model = st.selectbox("Select Groq Model:", MODEL_NAMES_GROQ)
    allow_web_search = False
    st.info("Web search is disabled for Groq models")
else:
    selected_model = st.selectbox("Select OpenAI Model:", MODEL_NAMES_OPENAI)
    allow_web_search = st.checkbox("Allow Web Search")

user_query = st.text_area(
    "Enter your query:",
    height=150,
    placeholder="Ask Anything!"
)

API_URL = "http://127.0.0.1:9999/chat"

# ---------------- Action ----------------
if st.button("Ask Agent!"):
    if not user_query.strip():
        st.warning("Please enter a query.")
    else:
        payload = {
            "model_name": selected_model,
            "model_provider": provider,
            "system_prompt": system_prompt,
            "messages": [user_query],
            "allow_search": allow_web_search
        }

        try:
            response = requests.post(API_URL, json=payload, timeout=60)

            if response.status_code != 200:
                st.error(f"Backend Error {response.status_code}")
                st.code(response.text)
            else:
                data = response.json()
                st.subheader("Agent Response")
                st.markdown(data["response"])

        except requests.exceptions.RequestException as e:
            st.error("Failed to connect to backend")
            st.code(str(e))
