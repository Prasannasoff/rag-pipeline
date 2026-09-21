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

# -----------------------------
# Prompt
# -----------------------------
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

def ask_question(question: str):

    # Retrieve relevant chunks
    documents = retriever.invoke(question)

    print("\nRetrieved chunks:")
    print("-" * 50)

    for i, document in enumerate(documents):

        print(f"\nChunk {i + 1}:")
        print(document.page_content[:300])

    # Combine retrieved context
    context = "\n\n".join(
        document.page_content
        for document in documents
    )

    # Create prompt
    messages = prompt.invoke({
        "context": context,
        "question": question
    })

    # Generate answer
    response = llm.invoke(messages)

    print("\nAnswer:")
    print("-" * 50)
    print(response.content)


if __name__ == "__main__":

    while True:

        question = input("\nAsk a question (type exit to quit): ")

        if question.lower() == "exit":
            break

        ask_question(question)