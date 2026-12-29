import os
import streamlit as st
import streamlit.components.v1 as components
from hybrid_rag import HybridRAGPipeline
from graph_viz import fetch_neo4j_subgraph, build_pyvis_html

st.set_page_config(
    page_title="TNAU Paddy Schemes Chatbot",
    page_icon="🌾",
    layout="wide"
)

st.title("🌾 TNAU Paddy Schemes Assistant (Hybrid RAG)")
st.caption("Powered by FAISS + BM25 (RRF) + Cross-Encoder Reranking + Neo4j Knowledge Graph")

# Cache the pipeline so FAISS, BM25, Cross-Encoder, and Neo4j persist across reruns
@st.cache_resource
def load_pipeline():
    return HybridRAGPipeline()

try:
    rag = load_pipeline()
except Exception as e:
    st.error(f"Failed to initialize Hybrid RAG pipeline: {e}")
    st.stop()

# --- Sidebar: Hybrid Retrieval & Graph Explorer Controls ---
with st.sidebar:
    st.header("Retrieval Settings")
    use_vector = st.toggle("Enable Vector Retrieval (FAISS)", value=True)
    use_bm25 = st.toggle(
        "Enable BM25 Keyword Fusion (RRF)",
        value=True,
        disabled=not use_vector
    )
    use_rerank = st.toggle(
        "Enable Cross-Encoder Reranking",
        value=True,
        disabled=not use_vector
    )
    use_graph = st.toggle("Enable Knowledge Graph (Neo4j)", value=True)
    top_k = st.slider("Vector Chunks (Top-K)", min_value=1, max_value=8, value=4)
    show_sources = st.toggle("Show Retrieved Sources", value=True)

    st.divider()
    st.header("Graph Explorer")
    show_kg_explorer = st.toggle("Show Full Knowledge Graph Explorer", value=False)
    kg_limit = st.slider(
        "Max Relationships to Render",
        min_value=15,
        max_value=150,
        value=50,
        step=5,
        disabled=not show_kg_explorer
    )

    st.divider()
    st.markdown("**Try asking:**")
    sample_questions = [
        "What is the subsidy and who to contact for Seed Village Scheme?",
        "Explain the Seed Multiplication Scheme of Paddy.",
        "Which officials implement paddy schemes at the village level?"
    ]
    for q in sample_questions:
        if st.button(q, use_container_width=True):
            st.session_state["pending_prompt"] = q

    if st.button("Clear Chat History", type="secondary", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --- Interactive Neo4j Knowledge Graph Explorer ---
if show_kg_explorer:
    with st.expander("Interactive Neo4j Knowledge Graph Explorer", expanded=True):
        st.caption("Drag nodes to rearrange, scroll to zoom, and hover over nodes/edges for details.")
        with st.spinner("Loading graph from Neo4j..."):
            try:
                records = fetch_neo4j_subgraph(
                    uri=os.environ["NEO4J_URI"],
                    username=os.environ["NEO4J_USERNAME"],
                    password=os.environ["NEO4J_PASSWORD"],
                    database=os.environ.get("NEO4J_DATABASE", "neo4j"),
                    limit=kg_limit
                )
                if records:
                    graph_html = build_pyvis_html(records, height="520px")
                    components.html(graph_html, height=540, scrolling=False)
                else:
                    st.info("No nodes found in Neo4j.")
            except Exception as e:
                st.error(f"Could not render Knowledge Graph: {e}")

# Warning if both retrievers are turned off
if not use_vector and not use_graph:
    st.warning(
        "Both Vector Retrieval and Knowledge Graph are disabled. "
        "Enable at least one in the sidebar for grounded answers."
    )

# --- Chat History Initialization ---
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Vanakkam! Ask me anything about Tamil Nadu paddy schemes, "
                "subsidies, eligibility rules, or the agricultural officers to contact."
            ),
            "vector_docs": [],
            "graph_facts": []
        }
    ]

# Helper to render source inspectors
def render_sources(vector_docs, graph_facts):
    if not (vector_docs or graph_facts):
        return
    with st.expander(
        f"Inspect Retrieved Sources ({len(graph_facts)} Graph Facts | {len(vector_docs)} Vector Chunks)"
    ):
        tab1, tab2 = st.tabs(["Knowledge Graph (Neo4j)", "Vector Chunks (FAISS / BM25 / Rerank)"])
        with tab1:
            if graph_facts:
                for fact in graph_facts:
                    st.markdown(f"- `{fact}`")
            else:
                st.info("No Knowledge Graph facts retrieved (disabled or no matching entities).")
        with tab2:
            if vector_docs:
                for i, doc in enumerate(vector_docs, 1):
                    st.markdown(f"**Chunk {i}**")
                    st.text(doc.page_content[:800] + ("..." if len(doc.page_content) > 800 else ""))
                    st.divider()
            else:
                st.info("Vector retrieval disabled or no chunks returned.")

# Display previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and show_sources:
            render_sources(msg.get("vector_docs", []), msg.get("graph_facts", []))

# Handle new user input (from chat box or sidebar sample buttons)
prompt = st.chat_input("Ask about paddy schemes, subsidies, or eligibility...")
if "pending_prompt" in st.session_state:
    prompt = st.session_state.pop("pending_prompt")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching FAISS, BM25 & Neo4j..."):
            result = rag.answer(
                query=prompt,
                use_vector=use_vector,
                use_bm25=use_bm25,
                use_rerank=use_rerank,
                use_graph=use_graph,
                k=top_k
            )
        st.markdown(result["answer"])
        if show_sources:
            render_sources(result["vector_docs"], result["graph_facts"])

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "vector_docs": result["vector_docs"],
        "graph_facts": result["graph_facts"]
    })