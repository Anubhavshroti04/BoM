import re
import streamlit as st
from app import build_rag_chain

st.set_page_config(page_title="Bank of Maharashtra Loan Chatbot")
st.title("Bank of Maharashtra Loan Chatbot")

qa_chain = build_rag_chain()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f"**You:** {msg['content']}")
    else:
        st.markdown(f"**Bot:** {msg['content']}")

user_query = st.text_input("Ask your question about Bank of Maharashtra loans:")

if user_query:
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.spinner("Fetching answer..."):
        try:
            result = qa_chain.invoke({"input": user_query})
            raw_answer = result.get("answer") or result.get("output_text") or str(result)

            # 🧹 Clean up
            answer = re.sub(r"\[/?INST\]", "", raw_answer)
            answer = re.sub(r"(?i)(question\s*:\s*)", "", answer)
            answer = re.sub(r"(?i)(answer\s*:\s*)", "", answer)
            answer = re.sub(r"\s+", " ", answer).strip()

            if not answer or len(answer) < 5:
                answer = "Sorry, I couldn't find that information. Please try rephrasing your question."

        except Exception as e:
            answer = f"Error: {str(e)}"
    
    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.markdown(f"**Bot:** {answer}")











