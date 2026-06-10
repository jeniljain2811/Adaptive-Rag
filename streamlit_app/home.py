"""
Home page for Adaptive RAG Chatbot.
"""

import streamlit as st
import uuid

# Configure page
st.set_page_config(page_title="Adaptive RAG - AI Chatbot", page_icon="💬")

st.title("🤖 Adaptive RAG Assistant")
st.markdown("""
    Welcome! This intelligent assistant uses **Agentic AI** to answer your questions using:
    - **Document Index**: Knowledge from your uploaded PDF/TXT files.
    - **General Knowledge**: Broad information from the LLM.
    - **Web Search**: Real-time information for up-to-date queries.
""")

# Initialize session ID if not present
if "session_id" not in st.session_state:
    st.session_state["session_id"] = str(uuid.uuid4())

if st.button("🚀 Start Chatting", type="primary", use_container_width=True):
    st.switch_page("pages/Chat.py")

with st.expander("ℹ️ How it works"):
    st.write("""
        1. **Upload**: Use the sidebar in the Chat page to upload documents.
        2. **Ask**: Type your question in the chat box.
        3. **Adaptive Routing**: The system automatically decides whether to search your docs, use its internal knowledge, or search the web.
    """)
