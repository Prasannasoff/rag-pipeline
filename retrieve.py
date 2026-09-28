from dotenv import load_dotenv

from typing import TypedDict
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from sentence_transformers import CrossEncoder
from langgraph.graph import StateGraph, START, END


load_dotenv()


CHROMA_PATH = "chroma_db"


# -----------------------------
# Embedding Model
# -----------------------------

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5"
)

reranker = CrossEncoder(
    "BAAI/bge-reranker-base"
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
        "k": 2
    }
)


# -----------------------------
# Groq LLM
# -----------------------------

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)

# Basically, in LangGraph, we define the flow of a pipeline by representing each module  as a node and connecting those nodes using edges which defines the execution flow.

# Here, we have one shared state class, `RAGState`, where the data produced by one node is stored and made available to the next node.

# The main advantage of using LangGraph is that we can dynamically control and change the flow of the RAG pipeline based on certain conditions. For example, if the retrieved context is not relevant enough, we can route the workflow back to query generation or retrieval, retry the process, and then continue to the answer generation once we have better results.


class RAGState(TypedDict):

    question: str

    generated_queries: list[str]

    retrieved_documents: list

    fused_documents: list

    reranked_documents: list

    context: str

    answer: str

# ============================================================
# Multi-Query Prompt
# ============================================================

multi_query_prompt = ChatPromptTemplate.from_template(
    """
You are generating search queries for a RAG system.

Generate 4 alternative search queries for the user's question.

IMPORTANT:
- Preserve the exact intent of the original question.
- Do not broaden the question or introduce new topics.
- Use different wording, terminology, and sentence structures.
- Keep the queries focused on the same information requested by the user.
- Do not answer the question.

Return only 4 search queries, one per line.

User question:
{question}
"""
)


# ============================================================
# Generate Multiple Queries
# ============================================================

def generate_queries_node(state: RAGState):

    print("NODE: Generate Multi Queries")
        
    question = state["question"]

    messages = multi_query_prompt.invoke({
        "question": question
    })

    response = llm.invoke(messages)

    queries = [
        query.strip()
        for query in response.content.split("\n")
        if query.strip()
    ]

    # Keep only first 3 queries
    queries = queries[:3]

    for i, query in enumerate(queries):
        print(f"{i + 1}. {query}")

    return {
        "generated_queries": queries
    }


# ============================================================
# Multi-Query Retrieval
# ============================================================

def retrieve_documents_node(state: RAGState):

    print("NODE: Retrieve Documents")

    queries = state["generated_queries"]

    # Store results separately for each query
    all_results = []

    for query in queries:

        documents = retriever.invoke(query)

        all_results.append({
            "query": query,
            "documents": documents
        })         
        # Here, each result is stored as a dictionary.
        # "query" is the key and the generated query(MultiQuery) is its value.
        # "documents" is the key and the list of retrieved documents is its value.
        # So, all_results contains a list of dictionaries,
        # where each dictionary stores one query and its retrieved documents.

    return {
        "retrieved_documents": all_results
    }

def reciprocal_rank_fusion_node(state: RAGState):

    # Each result contains the retrieved document (chunk) and its RRF score.
    # Chunks that appear across multiple queries can get a higher RRF score.

    print("NODE: RRF")

    all_results = state["retrieved_documents"]

    k = 60

    fused_scores = {}
    document_map = {}

    for result in all_results:

        documents = result["documents"]

        for rank, document in enumerate(documents, start=1):

            document_key = document.page_content.strip()

            # Store document
            document_map[document_key] = document             
            # document_map is a dictionary where:
            # document_key = retrieved chunk text (key)
            # document = complete LangChain Document object (value)
            # The Document object contains page_content and metadata.
            #
            # So, this stores:
            # retrieved chunk text as key -> complete Document object

            # Calculate RRF score
            score = 1 / (k + rank)

            if document_key not in fused_scores:
                fused_scores[document_key] = 0
                 # If this chunk is appearing for the first time,
                # create the chunk text as the key and set its score to 0.

            fused_scores[document_key] += score
                        # Here:
            # document_key = retrieved chunk text (key)
            # score = RRF score (value)
            #
            # If the same chunk is retrieved by multiple queries,
            # its RRF score is added to the existing score.
            #
            # So, chunks retrieved by multiple queries accumulate
            # a higher total RRF score.

    ranked_documents = sorted(
        fused_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )
     # Here, fused_scores contains:
    # retrieved chunk text -> total RRF score
    #
    # x[0] = key (chunk text)
    # x[1] = value (RRF score)
    #
    # We sort using x[1], which means we sort by RRF score.
    # reverse=True means the highest RRF score comes first.

    # Return documents in RRF order
    results = []

    for document_key, score in ranked_documents:

        document = document_map[document_key] #document = total LangChain Document Object

        results.append({
            "document": document,
            "score": score
        })

    return {
        "fused_documents": results
    }


# ============================================================
# Re-ranking
# ============================================================

def rerank_node(state: RAGState):

    # This checks the relevance between the original user question and each retrieved chunk.
    # The reranker uses the original user question, not the generated multi-queries.
    # It assigns a relevance score to each chunk and returns the top relevant chunks.

    print("NODE: Re-Rank")

    question = state["question"]

    fused_results = state["fused_documents"]

    # Take RRF ranked documents as candidates
    candidates = fused_results

    # Create question-document pairs
    pairs = [
        [question, result["document"].page_content]
        for result in candidates
    ]

    #This pair provides list like
#     [
#     [
#         "Why we built cdc architecture",
#         "The reason for building the CDC architecture was to solve..."
#     ],
#     [
#         "Why we built cdc architecture",
#         "The outbox table also provides a reliable source..."
#     ],
#     [
#         "Why we built cdc architecture",
#         "The snapshot function collects the required information..."
#     ]
# ]

    # Calculate relevance scores
    scores = reranker.predict(pairs)

    # Attach reranker score to each document
    reranked_results = []

    for result, score in zip(candidates, scores):

        reranked_results.append({
            "document": result["document"],
            "rrf_score": result["score"],
            "rerank_score": float(score)
        })

    # Sort by reranker score
    reranked_results.sort(
        key=lambda x: x["rerank_score"],
        reverse=True
    )

    reranked_results = reranked_results[:3]

    # Return top documents
    print(
        f"Documents after reranking: {len(reranked_results)}"
    )

    for i, result in enumerate(
        reranked_results
    ):

        print(
            f"\nRank {i + 1}"
        )

        print(
            f"RRF Score: "
            f"{result['rrf_score']:.6f}"
        )

        print(
            f"Rerank Score: "
            f"{result['rerank_score']:.6f}"
        )

        print(
            result["document"].page_content
        )

    return {
        "reranked_documents": reranked_results
    }

def build_context_node(state: RAGState):

    print("NODE: Build Context")

    reranked_documents = state["reranked_documents"]

    # Give top 2 documents to LLM
    context = "\n\n".join(
        result["document"].page_content
        for result in reranked_documents[:2]
    )

    return {
        "context": context
    }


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

def generate_answer_node(state: RAGState):

    question = state["question"]

    context = state["context"]

    print("NODE: Generate Answer")

    messages = prompt.invoke({

        "context": context,

        "question": question

    })

    response = llm.invoke(messages)

    answer = response.content

    return {
        "answer": answer
    }


def build_graph():

    graph = StateGraph(RAGState)


    # --------------------------------------------------------
    # Add Nodes
    # --------------------------------------------------------

    graph.add_node(
        "generate_queries",
        generate_queries_node
    )

    graph.add_node(
        "retrieve",
        retrieve_documents_node
    )

    graph.add_node(
        "rrf",
        reciprocal_rank_fusion_node
    )

    graph.add_node(
        "rerank",
        rerank_node
    )

    graph.add_node(
        "build_context",
        build_context_node
    )

    graph.add_node(
        "generate_answer",
        generate_answer_node
    )


    # --------------------------------------------------------
    # Add Edges
    # --------------------------------------------------------

    graph.add_edge(
        START,
        "generate_queries"
    )

    graph.add_edge(
        "generate_queries",
        "retrieve"
    )

    graph.add_edge(
        "retrieve",
        "rrf"
    )

    graph.add_edge(
        "rrf",
        "rerank"
    )

    graph.add_edge(
        "rerank",
        "build_context"
    )

    graph.add_edge(
        "build_context",
        "generate_answer"
    )

    graph.add_edge(
        "generate_answer",
        END
    )


    # --------------------------------------------------------
    # Compile
    # --------------------------------------------------------

    return graph.compile()

rag_graph = build_graph()


def ask_question(question: str):

    initial_state = {"question": question }

    result = rag_graph.invoke(
        initial_state
    )

    print("FINAL ANSWER")

    print(result["answer"]) 



# ============================================================
# Main
# ============================================================

if __name__ == "__main__":

    while True:

        question = input("\nAsk a question (type exit to quit): ")

        if question.lower() == "exit":
            break

        ask_question(question)