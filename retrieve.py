from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from langchain_core.prompts import ChatPromptTemplate


load_dotenv()


CHROMA_PATH = "chroma_db"


# -----------------------------
# Embedding Model
# -----------------------------

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5"
)


# -----------------------------
# Load Chroma
# -----------------------------

vector_store = Chroma(
    persist_directory=CHROMA_PATH,
    embedding_function=embeddings,
    collection_name="knowledge_base"
)


# -----------------------------
# Retriever
# -----------------------------

retriever = vector_store.as_retriever(
    search_kwargs={
        "k": 4
    }
)


# -----------------------------
# Groq LLM
# -----------------------------

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)


# ============================================================
# Multi-Query Prompt
# ============================================================

multi_query_prompt = ChatPromptTemplate.from_template(
    """
You are helping a RAG system retrieve information from internal
system architecture documentation.

Generate 4 different search queries for the user's question.

The queries should express the same information need using different
words, concepts, and technical terminology.

The goal is to improve document retrieval when the user's wording
does not exactly match the wording used in the documentation.

Do not answer the question.

Return only the 4 search queries, one per line.

User question:
{question}
"""
)


# ============================================================
# Generate Multiple Queries
# ============================================================

def generate_queries(question: str):

    messages = multi_query_prompt.invoke({
        "question": question
    })

    response = llm.invoke(messages)

    queries = [
        query.strip()
        for query in response.content.split("\n")
        if query.strip()
    ]

    # Keep only first 4 queries
    return queries[:4]


# ============================================================
# Multi-Query Retrieval
# ============================================================

def retrieve_documents(question: str):

    # Generate alternative queries
    queries = generate_queries(question)

    print("\nGenerated queries:")
    print("-" * 50)

    for i, query in enumerate(queries):
        print(f"{i + 1}. {query}")

    # Store unique documents
    unique_documents = {}

    # Search Chroma for every query
    for query in queries:

        documents = retriever.invoke(query)

        for document in documents:

            # Use document content as the unique key
            document_key = document.page_content.strip()

            if document_key not in unique_documents:
                unique_documents[document_key] = document

    return list(unique_documents.values())


# ============================================================
# Answer Prompt
# ============================================================

prompt = ChatPromptTemplate.from_template(
    """
You are a question-answering assistant for our internal system architecture.

Answer the user's question using ONLY the information provided in the context.

Before answering, understand what the user is asking and identify the relevant
concepts, components, relationships, reasons, and technical details from the
context. Think about the answer based on the context, but do not expose your
reasoning process.

Give a natural, direct answer to the question. Do not follow a fixed format
and do not create headings such as "Why", "What problem it solves", "How it
works", or "Result" unless the context or question naturally requires them.

Keep the answer specific to our system. Preserve the actual names of services,
databases, tables, Kafka, Debezium, PostgreSQL, outbox, ledger, and other
components when they are relevant.

Do not give generic textbook explanations when the context contains
system-specific information.

Do not add information that is not supported by the context.

Do not use Markdown bold formatting, unnecessary numbered lists, or decorative
formatting.

If multiple pieces of context are relevant, combine them into one coherent
answer instead of describing each retrieved chunk separately.

If the context does not contain enough information to answer the question,
say:

"I don't have enough information in the provided documents."

Context:
{context}

Question:
{question}

Answer:
"""
)


# ============================================================
# Ask Question
# ============================================================

def ask_question(question: str):

    # --------------------------------
    # Multi-query retrieval
    # --------------------------------

    documents = retrieve_documents(question)

    print("\nRetrieved chunks:")
    print("-" * 50)

    for i, document in enumerate(documents):

        print(f"\nChunk {i + 1}:")
        print(document.page_content)

    # --------------------------------
    # Combine retrieved context
    # --------------------------------

    context = "\n\n".join(
        document.page_content
        for document in documents
    )

    # --------------------------------
    # Create answer prompt
    # --------------------------------

    messages = prompt.invoke({
        "context": context,
        "question": question
    })

    # --------------------------------
    # Generate answer
    # --------------------------------

    response = llm.invoke(messages)

    print("\nAnswer:")
    print("-" * 50)
    print(response.content)


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":

    while True:

        question = input("\nAsk a question (type exit to quit): ")

        if question.lower() == "exit":
            break

        ask_question(question)