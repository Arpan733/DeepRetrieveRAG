import time
import streamlit as st
from src.pipeline.inference_pipeline import RAGPipeline


# -------------------------
# PAGE CONFIG
# -------------------------

st.set_page_config(page_title="RAG AI Assistant", layout="wide")

st.title("AI Research Assistant (Advanced RAG)")
st.write("Ask questions over your document collection.")

# -------------------------
# LOAD PIPELINE
# -------------------------

@st.cache_resource
def load_pipeline():
    return RAGPipeline()

pipeline = load_pipeline()

# -------------------------
# INPUT
# -------------------------

query = st.text_input("Enter your question:")

# -------------------------
# RUN PIPELINE
# -------------------------

if query:
    with st.spinner("Processing..."):

        start_time = time.time()

        result = pipeline.run(query)

        end_time = time.time()
        latency = round(end_time - start_time, 2)
    
    st.success(f"Response time: {latency} seconds")
    st.caption("Built with Hybrid Retrieval + Multi-Stage Reranking + LLM Compression")

    # -------------------------
    # DISPLAY RESULTS
    # -------------------------

    st.subheader("Final Answer")
    st.write(result["answer"])

    st.subheader("Evaluation")
    st.write(result["evaluation"])

    # -------------------------
    # QUERY INFO
    # -------------------------

    st.subheader("Query Understanding")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Query Type**")
        st.info(result["query_type"])

    with col2:
        st.markdown("**Rewritten Query**")
        st.info(result["rewritten_query"])

    # -------------------------
    # SOURCES
    # -------------------------

    st.subheader("Sources Used")

    for i, s in enumerate(result["sources"], 1):
        st.write(f"{i}. {s['source']} (page {s['page']})")

    # -------------------------
    # DEBUG VIEW (WOW FACTOR)
    # -------------------------

    with st.expander("See How the System Works (Debug View)"):
        st.write("### Full Pipeline Output")
        st.json(result)