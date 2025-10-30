import os
from dotenv import load_dotenv
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_huggingface.llms import HuggingFaceEndpoint
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain
from langchain_core.prompts import ChatPromptTemplate
import json
from huggingface_hub import InferenceClient

def _patched_post(self, *args, **kwargs):
    payload = kwargs.get("json", {})
    inputs = payload.get("inputs", "")
    params = payload.get("parameters", {})

    # Clean params for text-generation
    text_params = params.copy()

    # ChatCompletion supports only these parameters
    allowed_chat_params = {"temperature", "max_tokens", "top_p", "stop"}
    chat_safe_params = {k: v for k, v in params.items() if k in allowed_chat_params}

    try:
        
        output = self.text_generation(inputs, **text_params)
       
        return json.dumps([{"generated_text": output}]).encode("utf-8")

    except ValueError as e:
        if "Supported task: conversational" in str(e):
            messages = [{"role": "user", "content": inputs}]
            try:
                response = self.chat_completion(messages=messages, **chat_safe_params)
                text = response["choices"][0]["message"]["content"]
                return json.dumps([{"generated_text": text}]).encode("utf-8")
            except Exception as inner_e:
                raise RuntimeError(f"Chat-based fallback failed → {inner_e}") from inner_e
        raise

InferenceClient.post = _patched_post



os.environ["USER_AGENT"] = "AnubhavRAGApp/1.0"

def build_rag_chain():
    """Build RAG pipeline for Bank of Maharashtra Personal Loan page."""
    load_dotenv()
    HF_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN")
    if not HF_TOKEN:
        raise ValueError("Missing HUGGINGFACEHUB_API_TOKEN in .env file")

    URL = "https://bankofmaharashtra.in/personal-banking/loans/personal-loan"

    print("Loading webpage...")
    loader = WebBaseLoader(URL)
    docs = loader.load()

    print("Splitting text into chunks...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
    chunks = splitter.split_documents(docs)

    print("Creating embeddings...")
    embed_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    print("Creating FAISS vector store...")
    vectorstore = FAISS.from_documents(chunks, embed_model)
    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 4})

    print("Setting up LLM...")
    llm = HuggingFaceEndpoint(
    repo_id="HuggingFaceH4/zephyr-7b-beta", 
    max_new_tokens=200,
    temperature=0.7
)

    prompt = ChatPromptTemplate.from_template(
    """You are an expert assistant specializing in Bank of Maharashtra personal loans.
Use the context below to answer the user's question briefly and accurately.

Guidelines:
- Provide concise answers (2–4 sentences maximum)
- Do not repeat information
- Focus only on what is asked
- If not relevant, say "I could not find that information on the Bank of Maharashtra website."

Context:
{context}

Question: {input}

Answer (concise and factual):"""
)


    print("🔹 Building RAG chain...")
    combine_docs_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, combine_docs_chain)

    print("RAG pipeline ready!")
    return rag_chain


if __name__ == "__main__":
    qa_chain = build_rag_chain()
    while True:
        q = input("\nAsk about Bank of Maharashtra Personal Loan (or 'exit'): ")
        if q.lower() in ["exit", "quit"]:
            break
        result = qa_chain.invoke({"input": q})
        print("\nAnswer:", result["answer"])






































