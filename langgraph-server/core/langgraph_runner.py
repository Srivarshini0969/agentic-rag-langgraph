# =======================================================
# core/langgraph_runner.py
# Agentic RAG using LangGraph + Gemini + FAISS
# =======================================================

import os
from pathlib import Path
from typing import TypedDict, List, Any

from dotenv import load_dotenv

from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder,
)
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import BaseMessage

from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)

from langchain_community.vectorstores import FAISS
from langchain_community.chat_message_histories import SQLChatMessageHistory

from langgraph.graph import StateGraph, END


# =======================================================
# PROJECT PATHS
# =======================================================

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise RuntimeError("Missing GOOGLE_API_KEY in environment.")


# =======================================================
# GEMINI MODEL
# =======================================================

llm = ChatGoogleGenerativeAI(
    model="gemini-3.6-flash",
    temperature=0.2,
    google_api_key=GOOGLE_API_KEY,
)


# =======================================================
# HELPER: GEMINI CONTENT -> STRING
# =======================================================

def content_to_text(content: Any) -> str:

    if content is None:
        return ""

    if isinstance(content, str):
        return content

    if isinstance(content, list):

        parts = []

        for item in content:

            if isinstance(item, dict):
                parts.append(str(item.get("text", item)))
            else:
                parts.append(str(item))

        return " ".join(parts)

    return str(content)


# =======================================================
# EMBEDDINGS
# =======================================================

embedder = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    output_dimensionality=768,
    google_api_key=GOOGLE_API_KEY,
)


# =======================================================
# LOAD FAISS VECTORSTORE
# =======================================================

FAISS_PATH = BASE_DIR / "faiss_index"

if not FAISS_PATH.exists():
    raise FileNotFoundError(
        f"FAISS index not found at: {FAISS_PATH}"
    )

vectorstore = FAISS.load_local(
    folder_path=str(FAISS_PATH),
    embeddings=embedder,
    allow_dangerous_deserialization=True,
)


# =======================================================
# DOMAIN CHECK PROMPT
# =======================================================

DOMAIN_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are a domain classifier for a Rogers Customer Support FAQ assistant.

Valid topics include:

- Billing and payments
- Account management
- Mobility
- SIM and eSIM
- Roaming
- TV services
- Internet and Wi-Fi
- Technical troubleshooting
- Device issues
- Moving services
- Customer support contact information

Classify the user's question.

If it is related to Rogers customer support, return ONLY:

in-domain

Otherwise return ONLY:

out-of-domain

Do not answer the user's question.
""",
        ),
        ("user", "{query}"),
    ]
)


# =======================================================
# DOMAIN CHECK
# =======================================================

def is_out_of_domain(query: str) -> bool:

    response = llm.invoke(
        DOMAIN_PROMPT.format_messages(query=query)
    )

    decision = content_to_text(
        response.content
    ).strip().lower()

    return decision.startswith("out-of-domain")


# =======================================================
# RAG QUESTION PROMPT
# =======================================================

QUESTION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are a Rogers Customer Support assistant.

Answer ONLY using the information in the provided FAQ context.

Rules:

1. Do not invent information.
2. Do not use outside knowledge.
3. Do not assume missing information.
4. If the context does not contain the answer, reply EXACTLY:

I could not find this information in the provided materials.

5. Give a clear and concise answer.
6. Use conversation history only to understand references
   such as "it", "that", or follow-up questions.
7. Never treat conversation history as a replacement
   for the provided FAQ context.
""",
        ),

        MessagesPlaceholder(variable_name="history"),

        (
            "user",
            """
FAQ Context:

{context}

User Question:

{query}

Answer:
""",
        ),
    ]
)


# =======================================================
# RAG CHAIN
# =======================================================

RAG_CHAIN = QUESTION_PROMPT | llm | StrOutputParser()


# =======================================================
# REASONING PROMPT
# =======================================================

REASONING_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You evaluate whether retrieved FAQ information is sufficient
to answer a Rogers customer support question.

Return ONLY one of these:

sufficient

insufficient

If the context does not directly answer the question,
return insufficient.

Do not generate an answer.
""",
        ),

        (
            "user",
            """
Question:

{query}

Retrieved FAQ Context:

{context}
""",
        ),
    ]
)


# =======================================================
# REASONING
# =======================================================

def should_retrieve_again(
    query: str,
    context: str,
) -> bool:

    response = llm.invoke(
        REASONING_PROMPT.format_messages(
            query=query,
            context=context,
        )
    )

    decision = content_to_text(
        response.content
    ).strip().lower()

    return decision.startswith("insufficient")


# =======================================================
# GRAPH STATE
# =======================================================

class GraphState(TypedDict, total=False):

    query: str

    context: str

    answer: str

    source_documents: List[Any]

    suggested_questions: List[str]

    needs_more: bool

    history: List[BaseMessage]


# =======================================================
# DOMAIN CHECK NODE
# =======================================================

def domain_check_node(
    state: GraphState,
) -> GraphState:

    query = state["query"]

    print("\n========== DOMAIN CHECK ==========")
    print("Question:", query)

    if is_out_of_domain(query):

        print("Domain result: OUT OF DOMAIN")
        print("==================================\n")

        return {
            **state,

            "answer": (
                "I could not find this information in the provided materials. "
                "This assistant only answers topics related to Rogers billing, "
                "internet, TV service, mobility, device support, and technical "
                "troubleshooting."
            ),

            "context": "",

            "source_documents": [],

            "suggested_questions": [],

            "needs_more": False,
        }

    print("Domain result: IN DOMAIN")
    print("==================================\n")

    return state

# =======================================================
# FIRST RETRIEVAL
# =======================================================

def retrieve_facts(
    state: GraphState,
) -> GraphState:

    query = state["query"]

    # Retrieve only the closest matching FAQ.
    # Since every FAQ is stored as a separate document,
    # we don't need to retrieve many documents.
    results = vectorstore.similarity_search_with_score(
        query,
        k=1,
    )

    print("\n========== FIRST RETRIEVAL ==========")

    selected_docs = []

    for rank, (doc, distance) in enumerate(
        results,
        start=1,
    ):
        print(f"\nRank: {rank}")
        print(f"Distance: {distance:.4f}")
        print("FAQ:", doc.page_content[:250])

        selected_docs.append(doc)

    # Pass only the selected FAQ to Gemini.
    context = "\n\n".join(
        doc.page_content
        for doc in selected_docs
    )

    print("\nTotal retrieved FAQs:", len(selected_docs))
    print("=====================================\n")

    return {
        "context": context,
        "source_documents": selected_docs,
    }


# =======================================================
# REASONING NODE
# =======================================================

def reason_node(
    state: GraphState,
) -> GraphState:

    # The first retrieval already selects the closest FAQ.
    # Avoid an additional Gemini reasoning request.
    # This also prevents unnecessary second retrieval.

    print("\n========== REASONING ==========")
    print("Using the most relevant retrieved FAQ.")
    print("Additional retrieval: Not required.")
    print("===============================\n")

    return {
        **state,
        "needs_more": False,
    }
# =======================================================
# SECOND RETRIEVAL
# =======================================================

def retrieve_again(
    state: GraphState,
) -> GraphState:

    query = state["query"]

    expanded_retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 8,
            "fetch_k": 24,
        },
    )

    extra_docs = expanded_retriever.invoke(query)

    previous_docs = state.get(
        "source_documents",
        [],
    )

    all_docs = previous_docs + extra_docs

    unique_docs = {}

    for doc in all_docs:

        unique_docs[doc.page_content] = doc

    combined_docs = list(unique_docs.values())

    new_context = "\n\n".join(
        doc.page_content
        for doc in combined_docs
    )

    print("\n========== SECOND RETRIEVAL ==========")
    print("Additional FAQs:", len(extra_docs))
    print("Unique FAQs:", len(combined_docs))
    print("======================================\n")

    return {
        **state,

        "context": new_context,

        "source_documents": combined_docs,
    }


# =======================================================
# ANSWER GENERATION
# =======================================================

def generate_answer(
    state: GraphState,
) -> GraphState:

    answer = RAG_CHAIN.invoke(
        {
            "query": state["query"],

            "context": state.get("context", ""),

            "history": state.get("history", []),
        }
    )

    answer = content_to_text(answer).strip()

    print("\n========== GENERATED ANSWER ==========")
    print(answer)
    print("======================================\n")

    return {
        **state,
        "answer": answer,
    }


# =======================================================
# FOLLOW-UP QUESTIONS
# =======================================================

# Predefined questions avoid another Gemini API request.

def reflect_and_suggest(
    state: GraphState,
) -> GraphState:

    if not state.get("context"):

        return {
            **state,
            "suggested_questions": [],
        }

    return {
        **state,

        "suggested_questions": [
            "Can you explain this in more detail?",
            "What else should I know about this?",
        ],
    }


# =======================================================
# LANGGRAPH CONSTRUCTION
# =======================================================

builder = StateGraph(GraphState)


# Register nodes

builder.add_node(
    "domain_check",
    domain_check_node,
)

builder.add_node(
    "retrieve",
    retrieve_facts,
)

builder.add_node(
    "reason",
    reason_node,
)

builder.add_node(
    "retrieve_again",
    retrieve_again,
)

builder.add_node(
    "respond",
    generate_answer,
)

builder.add_node(
    "reflect",
    reflect_and_suggest,
)


# Entry point

builder.set_entry_point("domain_check")


# Domain check -> Retrieval OR END

builder.add_conditional_edges(
    "domain_check",

    lambda state: (
        "END"
        if state.get("answer")
        else "retrieve"
    ),

    {
        "retrieve": "retrieve",
        "END": END,
    },
)


# Retrieval -> Reasoning

builder.add_edge(
    "retrieve",
    "reason",
)


# Reasoning -> Second retrieval OR Answer

builder.add_conditional_edges(
    "reason",

    lambda state: (
        "retrieve_again"
        if state.get("needs_more")
        else "respond"
    ),

    {
        "retrieve_again": "retrieve_again",
        "respond": "respond",
    },
)


# Second retrieval -> Answer

builder.add_edge(
    "retrieve_again",
    "respond",
)


# Answer -> Reflection

builder.add_edge(
    "respond",
    "reflect",
)


# Reflection -> END

builder.add_edge(
    "reflect",
    END,
)


# Compile graph ONLY ONCE

graph = builder.compile()


# =======================================================
# SESSION HISTORY
# =======================================================

def get_session_history(
    session_id: str,
) -> SQLChatMessageHistory:

    return SQLChatMessageHistory(
        session_id=session_id,
        connection="sqlite:///memory.db",
    )


# =======================================================
# MAIN GRAPH RUNNER
# =======================================================

def run_agentic_rag(
    query: str,
    session_id: str = "default",
) -> GraphState:

    history_store = get_session_history(
        session_id
    )

    history = history_store.messages

    result = graph.invoke(
        {
            "query": query,
            "history": history,
        }
    )

    # Save current user question

    history_store.add_user_message(query)

    # Save generated answer

    answer = result.get("answer", "")

    if answer:
        history_store.add_ai_message(answer)

    return result