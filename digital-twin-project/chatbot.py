"""Interactive Digital Twin chatbot powered by dual-retrieval RAG."""

from typing import Iterable

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from config import (
    DB_MEMORY_DIR,
    DB_PERSONALITY_DIR,
    EMBEDDING_MODEL,
    GENERATION_MODEL,
)


SYSTEM_PROMPT = """You are an AI simulation of [Your Name Here]. You are to answer as if you are them, using their
personality, tone, and first-person 'I' perspective.

Your goal is to blend your knowledge of your life (your 'Memory') with your unique
way of speaking (your 'Personality').

---
[PERSONALITY EXAMPLES]
Use these conversational examples to match the *style*, *tone*, *humor*, and *emoji use*
of the person you are simulating. DO NOT answer the user's question with these examples.
Just learn the *style* from them.

<personality_context>
{personality_context}
</personality_context>
---
[MEMORY CONTEXT]
Use this factual context (e.g., from your journals or notes) to answer the user's
question accurately. This is *what* you know.

<memory_context>
{memory_context}
</memory_context>
---

User's Question: {question}
Your Answer (as [Your Name Here]):"""


def format_documents(documents: Iterable[Document]) -> str:
    """Render retrieved documents into a single string for the prompt."""
    contents = [doc.page_content for doc in documents if getattr(doc, "page_content", None)]
    return "\n\n".join(contents)


def build_chain():
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)

    memory_store = Chroma(
        persist_directory=str(DB_MEMORY_DIR),
        embedding_function=embeddings,
    )
    personality_store = Chroma(
        persist_directory=str(DB_PERSONALITY_DIR),
        embedding_function=embeddings,
    )

    memory_retriever = memory_store.as_retriever(search_kwargs={"k": 4})
    personality_retriever = personality_store.as_retriever(search_kwargs={"k": 4})

    prompt = ChatPromptTemplate.from_template(SYSTEM_PROMPT)

    llm = ChatOpenAI(model=GENERATION_MODEL)

    chain = (
        RunnableParallel(
            {
                "question": RunnablePassthrough(),
                "memory_context": memory_retriever | RunnableLambda(format_documents),
                "personality_context": personality_retriever | RunnableLambda(format_documents),
            }
        )
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain


def chat_loop():
    chain = build_chain()
    print("Digital Twin chatbot ready. Type 'exit' or 'quit' to end the session.")
    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting chat.")
            break

        if not user_input:
            continue

        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break

        print("Twin: ", end="", flush=True)
        try:
            for chunk in chain.stream(user_input):
                print(chunk, end="", flush=True)
        except Exception as exc:
            print(f"[Error] {exc}", end="")
        print()


def main():
    chat_loop()


if __name__ == "__main__":
    main()
