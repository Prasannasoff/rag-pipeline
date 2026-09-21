import os
from dotenv import load_dotenv
from langchain_community .document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

load_dotenv()

DATA_PATH = "../data/kafka.txt"
CHROMA_PATH = "chroma_db"

def ingest_documents():
    loader = TextLoader(DATA_PATH,
        encoding="utf-8")
    documents = loader.load() #A document loader reads the source file and converts it into LangChain's standardized Document representation, making the data easier to pass through subsequent LangChain components such as splitters, retrievers, and vector stores.
    
    document_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=120,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ]
    )

    chunks = document_splitter.split_documents(documents)
    
    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en-v1.5"
    )
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_PATH,
        collection_name="knowledge_base"
    )
    print("Documents successfully indexed.")

if __name__ == "__main__":
    ingest_documents()

