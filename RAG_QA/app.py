import os
import streamlit as st
from google import genai
from google.genai import types
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.schema import BaseMessage, HumanMessage, AIMessage
from dotenv import load_dotenv

# Load environment variables
load_dotenv("environment.env")

google_api_key = os.getenv("GOOGLE_API_KEY")
if not google_api_key:
    raise ValueError("❌ GOOGLE_API_KEY not found. Please check your environment.env file.")

# Configure Google GenAI client with API version 'v1alpha' for Gemini preview models
client = genai.Client(
    api_key=google_api_key,
    http_options=types.HttpOptions(api_version="v1alpha")
)

# Helper class to send chat messages to Gemini model via Google GenAI  
class CustomGeminiChat:
    def __init__(self, client, model="gemini-2.5-flash", temperature=0.3, max_output_tokens=1024):
        self.client = client
        self.model = model
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.chat = self.client.chats.create(model=model)

    def call(self, messages: list[BaseMessage]) -> AIMessage:
        prompt = "\n".join([m.content for m in messages if isinstance(m, HumanMessage)])
        response = self.chat.send_message(
            prompt,
            config=types.GenerateContentConfig(
                temperature=self.temperature,
                max_output_tokens=self.max_output_tokens,
            )
        )
        return AIMessage(content=response.text)

# Streamlit UI setup
st.set_page_config(page_title="Oilfield RAG Q&A Assistant", layout="wide")
st.title("🛢️ Oilfield Manuals Q&A Assistant (Gemini + RAG)")

# Load FAISS index
@st.cache_resource
def load_index():
    try:
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        return FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
    except Exception as e:
        st.error(f"❌ Could not load FAISS index: {e}")
        return None

vectorstore = load_index()

if vectorstore:
    query = st.text_input("🔍 Ask a question about oilfield operations or manuals:")
    if st.button("Get Answer") and query.strip():
        try:
            llm = CustomGeminiChat(client, model="gemini-2.5-flash")  # Use valid model here

            retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
            docs = retriever.get_relevant_documents(query)

            context = "\n\n".join([doc.page_content for doc in docs])
            full_prompt = f"Context:\n{context}\n\nQuestion: {query}"

            response_message = llm.call([HumanMessage(content=full_prompt)])

            st.subheader("🧠 Answer:")
            st.write(response_message.content)

        except Exception as e:
            st.error(f"⚠️ Model Error: {e}")
else:
    st.warning("Please run build_index.py to create your FAISS index first.")
