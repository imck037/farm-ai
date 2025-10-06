import argparse
import os
from typing import List, Dict, Any

from langchain.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.chat_models import ChatOpenAI
from langchain.chains import ConversationalRetrievalChain
from langchain.schema import Document

def load_documents(doc_dir: str) -> List[Document]:
    """
    Load documents (PDFs and text files) from doc_dir.
    You can extend this to other loaders (e.g., Unstructured, CSV, etc.)
    """
    docs: List[Document] = []
    # DirectoryLoader is convenient but supports configured loaders per extension.
    # We'll walk files and pick loader per extension for clarity.
    for root, _, files in os.walk(doc_dir):
        for f in files:
            path = os.path.join(root, f)
            if f.lower().endswith(".pdf"):
                loader = PyPDFLoader(path)
                parts = loader.load()
                docs.extend(parts)
            elif f.lower().endswith(".txt"):
                loader = TextLoader(path, encoding="utf8")
                docs.extend(loader.load())
            # add other extension handlers if needed
    return docs

def chunk_documents(docs: List[Document], chunk_size: int = 1000, chunk_overlap: int = 200) -> List[Document]:
    """
    Split large docs into smaller chunks for embedding & retrieval.
    """
    text_splitter = CharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    new_docs: List[Document] = []
    for d in docs:
        splits = text_splitter.split_text(d.page_content)
        for i, s in enumerate(splits):
            meta = dict(d.metadata) if d.metadata else {}
            meta.update({"chunk": i})
            new_docs.append(Document(page_content=s, metadata=meta))
    return new_docs

def build_vectorstore(docs: List[Document], persist_dir: str, embedding_model_name: str = "text-embedding-3-small") -> FAISS:
    """
    Build a FAISS vectorstore and persist it to disk.
    """
    embeddings = OpenAIEmbeddings(model=embedding_model_name)
    vectordb = FAISS.from_documents(docs, embeddings)
    FAISS.save_local(vectordb, persist_dir)
    return vectordb

def load_vectorstore(persist_dir: str, embedding_model_name: str = "text-embedding-3-small") -> FAISS:
    embeddings = OpenAIEmbeddings(model=embedding_model_name)
    vectordb = FAISS.load_local(persist_dir, embeddings)
    return vectordb

def create_conversational_chain(llm_model_name: str = "gpt-4o-mini", temperature: float = 0.0, retriever_k: int = 4, verbose: bool = False) -> ConversationalRetrievalChain:
    """
    Create an empty conversational chain. You must attach a retriever before using it,
    or pass the retriever into the chain builder (we'll do that in main).
    """
    llm = ChatOpenAI(model=llm_model_name, temperature=temperature)
    # We'll use ConversationalRetrievalChain.from_llm where we pass the retriever.
    return llm

def run_chat_loop(chain: ConversationalRetrievalChain):
    """
    Simple terminal chat loop. Keeps a chat_history list of (user, assistant) pairs.
    The chain returns both answer and source documents.
    """
    chat_history = []
    print("RAG Chatbot — type 'exit' or 'quit' to stop. Type 'sources' after an answer to see retrieved docs.")
    while True:
        query = input("\nYou: ").strip()
        if query.lower() in ("exit", "quit"):
            print("Goodbye 👋")
            break
        if query == "":
            continue

        result: Dict[str, Any] = chain({"question": query, "chat_history": chat_history})
        answer = result["answer"] if "answer" in result else result.get("result")
        source_docs = result.get("source_documents", [])

        # Append to history: many chain implementations expect list of tuples
        chat_history.append((query, answer))
        print("\nAssistant:\n" + answer)

        if source_docs:
            print("\n--- Sources (top {}):".format(len(source_docs)))
            for i, doc in enumerate(source_docs, start=1):
                # Display a short preview and metadata
                preview = doc.page_content[:300].replace("\n", " ")
                meta = getattr(doc, "metadata", {})
                source_line = meta.get("source") or meta.get("filename") or meta.get("path") or meta.get("document_id") or "unknown"
                print(f"[{i}] source: {source_line} — preview: {preview}...")
        else:
            print("(no source documents returned)")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs", type=str, required=True, help="Directory with documents to index (PDF, .txt)")
    parser.add_argument("--persist_dir", type=str, default="./vectordb", help="Directory to save/load vectorstore")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild the vectorstore from docs")
    parser.add_argument("--chunk_size", type=int, default=1000, help="Document chunk size")
    parser.add_argument("--chunk_overlap", type=int, default=200, help="Chunk overlap")
    parser.add_argument("--k", type=int, default=4, help="Retriever: how many docs to return")
    parser.add_argument("--embedding_model", type=str, default="text-embedding-3-small", help="Embedding model name for OpenAIEmbeddings")
    parser.add_argument("--llm_model", type=str, default="gpt-4o-mini", help="LLM model name for ChatOpenAI")
    args = parser.parse_args()

    if "OPENAI_API_KEY" not in os.environ:
        raise RuntimeError("Please set OPENAI_API_KEY in your environment")

    # Build or load vectordb
    if args.rebuild or not os.path.exists(args.persist_dir) or not any(os.scandir(args.persist_dir)):
        print("Loading source documents from:", args.docs)
        raw_docs = load_documents(args.docs)
        print(f"Loaded {len(raw_docs)} documents.")
        docs = chunk_documents(raw_docs, chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)
        print(f"Created {len(docs)} document chunks.")
        print("Building vectorstore (this may take a while)...")
        vectordb = build_vectorstore(docs, args.persist_dir, embedding_model_name=args.embedding_model)
        print("Saved vectorstore to", args.persist_dir)
    else:
        print("Loading vectorstore from", args.persist_dir)
        vectordb = load_vectorstore(args.persist_dir, embedding_model_name=args.embedding_model)

    # Create retriever and chain
    retriever = vectordb.as_retriever(search_kwargs={"k": args.k})
    llm = ChatOpenAI(model=args.llm_model, temperature=0.0)
    # ConversationalRetrievalChain usually constructed via from_llm
    chain = ConversationalRetrievalChain.from_llm(llm=llm, retriever=retriever, return_source_documents=True)

    # Run CLI chat loop
    run_chat_loop(chain)


if __name__ == "__main__":
    main()
