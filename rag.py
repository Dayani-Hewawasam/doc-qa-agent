import os

import chromadb
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

load_dotenv()  # reads GROQ_API_KEY from the .env file

MODEL_NAME = "openai/gpt-oss-20b"   # the LLM on Groq
TOP_K = 4                                # how many chunks to use

# Load things once (so every question is fast)
embedder = SentenceTransformer("all-MiniLM-L6-v2")
collection = chromadb.PersistentClient(path="chroma_db").get_collection("docs")
client = Groq(api_key=os.getenv("GROQ_API_KEY"))


# PART 1: find the best chunks for a question
def retrieve(question, k=TOP_K):
    result = collection.query(
        query_embeddings=embedder.encode([question]).tolist(),
        n_results=k,
        include=["documents", "metadatas"],
    )
    return list(zip(result["documents"][0], result["metadatas"][0]))


# PART 2: ask the LLM to answer using ONLY those chunks
def answer(question):
    chunks = retrieve(question)

    context = ""
    for doc, meta in chunks:
        context += f"[Source: {meta['source']}, page {meta['page']}]\n{doc}\n\n"

    prompt = (
        "You are a helpful assistant. Answer the question using ONLY the context below.\n"
        "If the answer is not in the context, say: \"I don't know based on the documents.\"\n"
        "At the end, cite the source file and page you used.\n\n"
        f"CONTEXT:\n{context}\n"
        f"QUESTION: {question}"
    )

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,   # 0 = stable, factual answers
    )
    return response.choices[0].message.content


# PART 3 (for later): ask the LLM with NO documents, to compare accuracy
def answer_without_rag(question):
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": question}],
        temperature=0,
    )
    return response.choices[0].message.content


if __name__ == "__main__":
    while True:
        q = input("\nAsk a question (or type 'exit'): ")
        if q.strip().lower() == "exit":
            break
        print("\nANSWER:\n" + answer(q))