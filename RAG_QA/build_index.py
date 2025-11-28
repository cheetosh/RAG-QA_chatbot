import os
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Path to your PDF
PDF_PATH = "oilfield_manual_demo.pdf"

if not os.path.exists(PDF_PATH):
    raise FileNotFoundError(f"❌ PDF not found at {PDF_PATH}. Please place your file in the project folder.")

# Load and split PDF
loader = PyPDFLoader(PDF_PATH)
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_documents(docs)

# Generate embeddings
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Create FAISS index
vectorstore = FAISS.from_documents(chunks, embeddings)
os.makedirs("faiss_index", exist_ok=True)
vectorstore.save_local("faiss_index")

print("✅ FAISS index created successfully and saved to 'faiss_index/'")
