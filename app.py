import streamlit as st
import os
from dotenv import load_dotenv

# Gemini
from langchain_google_genai import ChatGoogleGenerativeAI

# Loaders
from langchain_community.document_loaders import PyPDFLoader, TextLoader

# Prompt
from langchain_core.prompts import PromptTemplate


# Load env

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    st.error("❌ GOOGLE_API_KEY not found. Check your .env file")
    st.stop()

# LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=api_key,
    temperature=0
)

# PROMPT 
prompt = PromptTemplate.from_template("""
You are an expert summarizer.

Summarize the following article clearly and concisely:

{article}

Provide:
- Key points
- Short summary
""")

chain = prompt | llm

# Text extraction
def extract_text(file):
    file_path = f"temp_{file.name}"

    with open(file_path, "wb") as f:
        f.write(file.getbuffer())

    ext = file.name.split(".")[-1].lower()

    try:
        if ext == "pdf":
            loader = PyPDFLoader(file_path)
            docs = loader.load()
            text = "\n".join([doc.page_content for doc in docs])

        elif ext == "txt":
            loader = TextLoader(file_path)
            docs = loader.load()
            text = docs[0].page_content

        else:
            text = "Unsupported file type"

    except Exception as e:
        text = f"Error: {str(e)}"

    #Cleanup temp file
    if os.path.exists(file_path):
        os.remove(file_path)

    return text


# Streamlit Ui
st.set_page_config(page_title="Article Summarizer", layout="centered")

st.title("Article Summarizer")

# Input
article_text = st.text_area("Paste your article:")

# Upload
uploaded_file = st.file_uploader("Upload file (PDF/TXT)", type=["pdf", "txt"])

# Button
if st.button("Summarize"):

    final_text = ""

    # Case 1: File
    if uploaded_file:
        final_text = extract_text(uploaded_file)

    # Case 2: Text
    elif article_text:
        final_text = article_text

    else:
        st.warning("Please enter or upload an article")
        st.stop()

    #Limit size (Gemini safe)
    final_text = final_text[:10000]

    with st.spinner("Summarizing..."):
        try:
            result = chain.invoke({"article": final_text})
            summary = result.content

            st.subheader("Summary")
            st.write(summary)

        except Exception as e:
            st.error(f"Error: {str(e)}")