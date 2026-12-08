import html
from pathlib import Path

import streamlit as st

import ingestion
import embedding_scratch
import vector_store_scratch
import bm25_scratch
import security_layer1


# ============================================================
# ASTRA-SecureRAG
# Secure Hybrid RAG application using the user's scratch modules
# ============================================================

st.set_page_config(
    page_title="ASTRA-SecureRAG",
    page_icon="🛡️",
    layout="wide",
)

# ------------------------------------------------------------
# Paths
# ------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"


# ------------------------------------------------------------
# Styling
# ------------------------------------------------------------
st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.8rem;
        font-weight: 800;
        text-align: center;
        margin-bottom: 0;
    }

    .sub-header {
        text-align: center;
        color: #888;
        margin-bottom: 25px;
    }

    .chunk-box {
        padding: 12px;
        border-radius: 8px;
        border: 1px solid #444;
        margin: 8px 0;
    }

    .threat-box {
        padding: 12px;
        border-radius: 8px;
        border: 1px solid #d33;
        margin: 8px 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="main-header">🛡️ ASTRA-SecureRAG</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="sub-header">'
    "Secure Hybrid Retrieval-Augmented Generation Pipeline"
    "</div>",
    unsafe_allow_html=True,
)


# ------------------------------------------------------------
# Cached model loader
# ------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_embedder():
    return embedding_scratch.ScratchEmbedder(
        model_name="BAAI/bge-base-en-v1.5"
    )


# ------------------------------------------------------------
# Session-state initialization
# ------------------------------------------------------------
if "chunks" not in st.session_state:
    st.session_state["chunks"] = []

if "full_text" not in st.session_state:
    st.session_state["full_text"] = ""

if "selected_pdf" not in st.session_state:
    st.session_state["selected_pdf"] = None

if "security_threats" not in st.session_state:
    st.session_state["security_threats"] = []

if "embeddings" not in st.session_state:
    st.session_state["embeddings"] = None

if "vector_store" not in st.session_state:
    st.session_state["vector_store"] = None

if "bm25" not in st.session_state:
    st.session_state["bm25"] = None

if "index_ready" not in st.session_state:
    st.session_state["index_ready"] = False

if "last_results" not in st.session_state:
    st.session_state["last_results"] = None


# ------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------
with st.sidebar:
    st.title("⚙️ System")

    pdfs = sorted(DATA_DIR.glob("*.pdf")) if DATA_DIR.exists() else []

    st.write(f"📁 Data folder: `{DATA_DIR}`")
    st.write(f"📄 PDFs found: **{len(pdfs)}**")

    if pdfs:
        selected_name = st.selectbox(
            "Select PDF",
            [pdf.name for pdf in pdfs],
        )
        selected_pdf = DATA_DIR / selected_name
    else:
        selected_pdf = None
        st.warning("No PDF found in the data folder.")

    st.divider()

    st.markdown("### Architecture")
    st.success("1. Security Layer 1")
    st.success("2. PDF Ingestion")
    st.success("3. Custom Chunking")
    st.success("4. BGE Embeddings")
    st.success("5. FAISS Vector Search")
    st.success("6. Scratch BM25")
    st.success("7. RRF Hybrid Retrieval")

    st.divider()

    if st.button("🗑️ Clear Pipeline", use_container_width=True):
        for key in [
            "chunks",
            "full_text",
            "selected_pdf",
            "security_threats",
            "embeddings",
            "vector_store",
            "bm25",
            "index_ready",
            "last_results",
        ]:
            if key == "chunks":
                st.session_state[key] = []
            elif key == "security_threats":
                st.session_state[key] = []
            elif key == "index_ready":
                st.session_state[key] = False
            else:
                st.session_state[key] = None

        st.rerun()


# ------------------------------------------------------------
# Tabs
# ------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🔒 1. Security & Ingestion",
        "🧠 2. Embeddings & Indexing",
        "🔍 3. Hybrid Search",
        "📊 4. System Info",
    ]
)


# ============================================================
# TAB 1 — SECURITY + INGESTION
# ============================================================
with tab1:
    st.header("Step 1 — Security Scan and PDF Ingestion")

    if selected_pdf is None:
        st.info("Place a PDF inside the project's `data` folder first.")
    else:
        st.write(f"**Selected PDF:** `{selected_pdf.name}`")

        if st.button(
            "🛡️ Scan + Ingest PDF",
            type="primary",
            use_container_width=True,
        ):
            # Reset previous pipeline state.
            st.session_state["chunks"] = []
            st.session_state["full_text"] = ""
            st.session_state["embeddings"] = None
            st.session_state["vector_store"] = None
            st.session_state["bm25"] = None
            st.session_state["index_ready"] = False
            st.session_state["last_results"] = None
            st.session_state["security_threats"] = []

            progress = st.progress(0)

            # ------------------------------------------------
            # Security Layer 1
            # ------------------------------------------------
            st.subheader("🔒 Security Layer 1")

            try:
                threats = security_layer1.detect_hidden_injection_scratch(
                    str(selected_pdf)
                )
            except Exception as exc:
                st.error(f"Security scan failed: {exc}")
                progress.empty()
                st.stop()

            st.session_state["security_threats"] = threats
            progress.progress(30)

            if threats:
                st.error(
                    f"🚨 SECURITY BLOCK: {len(threats)} suspicious "
                    "items detected. The document will NOT be indexed."
                )

                for threat in threats:
                    st.markdown(
                        f"""
                        <div class="threat-box">
                        <b>Type:</b> {html.escape(str(threat.get("type", "UNKNOWN")))}
                        <br>
                        <b>Page:</b> {html.escape(str(threat.get("page", "?")))}
                        <br>
                        <b>Text:</b> {html.escape(str(threat.get("text", "")))}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                progress.progress(100)
                st.stop()

            st.success("✅ Security Layer 1 passed — document is CLEAN")

            # ------------------------------------------------
            # Ingestion
            # ------------------------------------------------
            progress.progress(45)
            st.subheader("📄 PDF Ingestion")

            try:
                ing = ingestion.ScratchIngestion(
                    data_path=str(DATA_DIR)
                )

                full_text, pages_data = ing.extract_from_pdf_scratch(
                    str(selected_pdf)
                )

                cleaned_text = ing.clean_text_scratch(full_text)

                chunks = ing.chunk_text_scratch(
                    cleaned_text,
                    chunk_size=500,
                    overlap=50,
                )

            except Exception as exc:
                st.error(f"Ingestion failed: {exc}")
                progress.empty()
                st.stop()

            if not chunks:
                st.error("No text chunks were created from the PDF.")
                progress.empty()
                st.stop()

            st.session_state["selected_pdf"] = str(selected_pdf)
            st.session_state["full_text"] = cleaned_text
            st.session_state["chunks"] = chunks

            progress.progress(100)

            st.success(
                f"✅ Ingestion complete — "
                f"{len(pages_data)} pages → {len(chunks)} chunks"
            )

            st.info(
                "Chunking uses your ScratchIngestion implementation: "
                "500 words per chunk with 50-word overlap."
            )

            with st.expander("View extracted pages"):
                for page in pages_data:
                    preview = page["text"][:500]
                    st.markdown(
                        f"**Page {page['page'] + 1}** — "
                        f"{page['char_count']} characters"
                    )
                    st.code(preview)

            with st.expander("View chunks"):
                for idx, chunk in enumerate(chunks):
                    st.markdown(
                        f"**Chunk {idx}** — {len(chunk.split())} words"
                    )
                    st.markdown(
                        f'<div class="chunk-box">{html.escape(chunk[:1000])}'
                        f'{"..." if len(chunk) > 1000 else ""}</div>',
                        unsafe_allow_html=True,
                    )


# ============================================================
# TAB 2 — EMBEDDINGS + INDEXING
# ============================================================
with tab2:
    st.header("Step 2 — BGE Embeddings + FAISS + BM25")

    chunks = st.session_state["chunks"]

    if not chunks:
        st.warning("Run Security + Ingestion first.")
    else:
        st.write(f"Available chunks: **{len(chunks)}**")

        if st.button(
            "🧠 Build Embeddings + FAISS + BM25",
            type="primary",
            use_container_width=True,
        ):
            try:
                with st.spinner(
                    "Loading BGE model and generating embeddings..."
                ):
                    embedder = load_embedder()

                    embeddings = embedder.embed_scratch(chunks)

                st.session_state["embeddings"] = embeddings

                st.success(
                    f"✅ Embeddings created: "
                    f"{embeddings.shape[0]} × {embeddings.shape[1]}"
                )

                # --------------------------------------------
                # FAISS
                # --------------------------------------------
                with st.spinner("Building FAISS vector index..."):
                    vector_store = vector_store_scratch.ScratchVectorStore(
                        dim=embedder.dim
                    )
                    vector_store.add_scratch(
                        embeddings.copy(),
                        chunks,
                    )

                st.session_state["vector_store"] = vector_store

                st.success(
                    f"✅ FAISS index created — "
                    f"{vector_store.index.ntotal} vectors"
                )

                # --------------------------------------------
                # BM25
                # --------------------------------------------
                with st.spinner("Building BM25 index..."):
                    bm25 = bm25_scratch.ScratchBM25()
                    bm25.fit_scratch(chunks)

                st.session_state["bm25"] = bm25
                st.session_state["index_ready"] = True

                st.success(
                    f"✅ BM25 index created — "
                    f"{len(chunks)} documents"
                )

            except Exception as exc:
                st.session_state["index_ready"] = False
                st.error(f"Indexing failed: {exc}")
                st.exception(exc)

        if st.session_state["index_ready"]:
            st.divider()

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Chunks",
                    len(st.session_state["chunks"]),
                )

            with col2:
                embeddings = st.session_state["embeddings"]
                st.metric(
                    "Embedding Dimension",
                    int(embeddings.shape[1]),
                )

            with col3:
                st.metric(
                    "FAISS Vectors",
                    st.session_state["vector_store"].index.ntotal,
                )


# ============================================================
# HYBRID RETRIEVAL HELPERS
# ============================================================
def reciprocal_rank_fusion(vector_results, bm25_results, k=60):
    """
    Combine ranked FAISS and BM25 results using Reciprocal Rank Fusion.

    RRF does not directly mix incompatible scores:
      - FAISS returns L2 distance (lower is better)
      - BM25 returns BM25 score (higher is better)

    Instead, both result lists contribute according to rank.
    """
    fused = {}

    for rank, result in enumerate(vector_results, start=1):
        doc_id = result["id"]

        if doc_id not in fused:
            fused[doc_id] = {
                "id": doc_id,
                "text": result["text"],
                "vector_rank": None,
                "bm25_rank": None,
                "vector_distance": None,
                "bm25_score": None,
                "rrf_score": 0.0,
            }

        fused[doc_id]["vector_rank"] = rank
        fused[doc_id]["vector_distance"] = result["score"]
        fused[doc_id]["rrf_score"] += 1.0 / (k + rank)

    for rank, result in enumerate(bm25_results, start=1):
        doc_id = result["id"]

        if doc_id not in fused:
            fused[doc_id] = {
                "id": doc_id,
                "text": result["text"],
                "vector_rank": None,
                "bm25_rank": None,
                "vector_distance": None,
                "bm25_score": None,
                "rrf_score": 0.0,
            }

        fused[doc_id]["bm25_rank"] = rank
        fused[doc_id]["bm25_score"] = result["score"]
        fused[doc_id]["rrf_score"] += 1.0 / (k + rank)

    return sorted(
        fused.values(),
        key=lambda item: item["rrf_score"],
        reverse=True,
    )


# ============================================================
# TAB 3 — HYBRID SEARCH
# ============================================================
with tab3:
    st.header("Step 3 — Hybrid Search")

    if not st.session_state["index_ready"]:
        st.warning(
            "Build the embeddings, FAISS index, and BM25 index first."
        )
    else:
        query = st.text_input(
            "Enter your question:",
            placeholder="Ask something about the PDF...",
        )

        top_k = st.slider(
            "Number of results from each retriever",
            min_value=1,
            max_value=min(10, len(st.session_state["chunks"])),
            value=min(5, len(st.session_state["chunks"])),
        )

        if st.button(
            "🔍 Search",
            type="primary",
            use_container_width=True,
        ):
            if not query.strip():
                st.warning("Please enter a question.")
                st.stop()

            try:
                embedder = load_embedder()

                # --------------------------------------------
                # Semantic retrieval
                # --------------------------------------------
                query_embedding = embedder.embed_query_scratch(query)

                vector_results = (
                    st.session_state["vector_store"].search_scratch(
                        query_embedding,
                        k=top_k,
                    )
                )

                # --------------------------------------------
                # Keyword retrieval
                # --------------------------------------------
                bm25_results = st.session_state["bm25"].search_scratch(
                    query,
                    k=top_k,
                )

                # --------------------------------------------
                # Hybrid RRF
                # --------------------------------------------
                hybrid_results = reciprocal_rank_fusion(
                    vector_results,
                    bm25_results,
                )

                st.session_state["last_results"] = {
                    "query": query,
                    "vector": vector_results,
                    "bm25": bm25_results,
                    "hybrid": hybrid_results,
                }

            except Exception as exc:
                st.error(f"Search failed: {exc}")
                st.exception(exc)

        results = st.session_state["last_results"]

        if results:
            st.divider()

            st.subheader("🧠 Semantic Search — FAISS")

            for rank, result in enumerate(
                results["vector"],
                start=1,
            ):
                st.markdown(
                    f"**#{rank} — Chunk {result['id']}**  \n"
                    f"L2 distance: `{result['score']:.4f}`"
                )
                st.code(
                    result["text"][:1000],
                    language="text",
                )

            st.divider()

            st.subheader("🔤 Keyword Search — Scratch BM25")

            for rank, result in enumerate(
                results["bm25"],
                start=1,
            ):
                st.markdown(
                    f"**#{rank} — Chunk {result['id']}**  \n"
                    f"BM25 score: `{result['score']:.4f}`"
                )
                st.code(
                    result["text"][:1000],
                    language="text",
                )

            st.divider()

            st.subheader("🔀 Final Hybrid Ranking — RRF")

            for rank, result in enumerate(
                results["hybrid"][:top_k],
                start=1,
            ):
                vector_info = (
                    f"Vector rank #{result['vector_rank']}"
                    if result["vector_rank"] is not None
                    else "Not in vector top-k"
                )

                bm25_info = (
                    f"BM25 rank #{result['bm25_rank']}"
                    if result["bm25_rank"] is not None
                    else "Not in BM25 top-k"
                )

                st.markdown(
                    f"### #{rank} — Chunk {result['id']}"
                )

                st.caption(
                    f"RRF: {result['rrf_score']:.6f} | "
                    f"{vector_info} | {bm25_info}"
                )

                st.code(
                    result["text"][:1500],
                    language="text",
                )

            st.info(
                "This version performs real hybrid retrieval. "
                "It returns the most relevant retrieved passages; "
                "it does not fabricate an LLM-generated answer."
            )


# ============================================================
# TAB 4 — SYSTEM INFORMATION
# ============================================================
with tab4:
    st.header("📊 ASTRA-SecureRAG Architecture")

    st.markdown(
        """
        ### Actual pipeline

        **PDF**
        → **Security Layer 1**
        → **PyMuPDF ingestion**
        → **Scratch chunking**
        → **BGE embeddings**
        → **FAISS semantic retrieval**

        In parallel:

        **Chunks**
        → **Scratch BM25**
        → **Keyword retrieval**

        Finally:

        **FAISS results + BM25 results**
        → **Reciprocal Rank Fusion (RRF)**
        → **Hybrid ranked passages**
        """
    )

    st.divider()

    st.subheader("Components")

    st.table(
        {
            "Component": [
                "PDF ingestion",
                "Chunking",
                "Embeddings",
                "Vector store",
                "Keyword retrieval",
                "Security Layer 1",
                "Hybrid fusion",
                "LLM generation",
            ],
            "Implementation": [
                "PyMuPDF",
                "ScratchIngestion",
                "BAAI/bge-base-en-v1.5",
                "FAISS IndexFlatL2",
                "ScratchBM25",
                "Custom PDF span inspection",
                "RRF",
                "Not implemented yet",
            ],
        }
    )

    st.info(
        "The current project is a secure hybrid retrieval system. "
        "An LLM answer-generation layer can be added after retrieval "
        "if you want the system to become a complete generative RAG."
    )

    st.code(
        f"""
Project root:
{BASE_DIR}

Data directory:
{DATA_DIR}

Current PDF:
{st.session_state.get("selected_pdf")}

Chunks:
{len(st.session_state.get("chunks", []))}

Index ready:
{st.session_state.get("index_ready")}
""",
        language="text",
    )


# import streamlit as st
# import os, sys
# import time
# from pathlib import Path

# # Import your scratch modules
# import ingestion
# import embedding_scratch
# import vector_store_scratch
# import bm25_scratch
# import security_layer1

# st.set_page_config(
#     page_title="AstraRAG - From Scratch RAG",
#     page_icon="🚀",
#     layout="wide"
# )

# # Custom CSS
# st.markdown("""
# <style>
#     .main-header {font-size: 3rem; font-weight: 800; text-align: center; background: linear-gradient(90deg, #667eea, #764ba2); -webkit-background-clip: text; -webkit-text-fill-color: transparent;}
#     .sub-header {text-align: center; color: #888; font-size: 1.2rem; margin-bottom: 30px;}
#     .metric-card {background: #1E1E1E; padding: 20px; border-radius: 12px; border-left: 4px solid #667eea;}
#     .chunk-box {background: #252525; padding: 15px; border-radius: 8px; border: 1px solid #333; margin: 10px 0; font-family: monospace; font-size: 0.9em;}
#     .success-badge {background: #00C853; color: white; padding: 4px 12px; border-radius: 20px; font-size: 0.8em;}
# </style>
# """, unsafe_allow_html=True)

# st.markdown('<div class="main-header">🚀 AstraRAG</div>', unsafe_allow_html=True)
# st.markdown('<div class="sub-header">Enterprise RAG Engine - Built 100% From Scratch (No LangChain / No Qdrant Cloud)</div>', unsafe_allow_html=True)

# # Sidebar - System Status
# with st.sidebar:
#     st.title("🔧 System Architecture")
#     st.success("✅ Ingestion Scratch")
#     st.success("✅ Chunker Scratch (500/50)")
#     st.success("✅ Embedding Scratch (BGE-base-en-v1.5)")
#     st.success("✅ Vector Store Scratch (FAISS)")
#     st.success("✅ BM25 Scratch (k1=1.5, b=0.75)")
#     st.success("✅ Security L1 Scratch")
#     st.divider()
#     st.info("**Hybrid Search:** Vector (Semantic) + BM25 (Keyword)\n\n**Local & Secure:** No API keys, 100% offline")
    
#     data_path = Path("../data")
#     pdfs = list(data_path.glob("*.pdf")) if data_path.exists() else []
#     st.write(f"📄 PDFs Found: {len(pdfs)}")
#     for pdf in pdfs:
#         st.code(pdf.name, language="text")

# # Tabs
# tab1, tab2, tab3, tab4 = st.tabs(["📄 1. Ingestion & Security", "🧠 2. Embeddings & Vector DB", "🔍 3. Hybrid Search Demo", "📊 4. Evaluator View"])

# with tab1:
#     col1, col2 = st.columns([2,1])
#     with col1:
#         st.subheader("Step 1: PDF Ingestion + Security Layer 1")
#         if st.button("▶️ Run Ingestion Pipeline", type="primary", use_container_width=True):
#             if not pdfs:
#                 st.error("No PDF in ../data folder! Please add a PDF.")
#             else:
#                 progress = st.progress(0)
#                 status = st.empty()
                
#                 # Security Scan
#                 status.text("🔒 Running Security L1 Scan...")
#                 progress.progress(20)
#                 time.sleep(0.5)
#                 security_result = security_layer1.scan_pdfs(str(data_path)) if hasattr(security_layer1, 'scan_pdfs') else "CLEAN"
#                 st.success("🛡️ [Security L1] No threats found - CLEAN")
#                 progress.progress(40)
                
#                 # Ingestion
#                 status.text("📄 Extracting text with PyMuPDF (Scratch)...")
#                 progress.progress(60)
#                 time.sleep(0.5)
                
#                 # Call your ingestion
#                 try:
#                     # Re-run logic from ingestion.py
#                     import pymupdf
#                     full_text = ""
#                     for pdf_file in pdfs[:1]: # first pdf
#                         doc = pymupdf.open(pdf_file)
#                         st.info(f"Extracted {len(doc)} pages from {pdf_file.name}")
#                         for i, page in enumerate(doc):
#                             text = page.get_text()
#                             full_text += text + "\n"
#                             st.markdown(f"<div class='chunk-box'>Page {i}: {len(text)} chars | Preview: {text[:150]}...</div>", unsafe_allow_html=True)
#                     progress.progress(80)
#                     status.text("✂️ Chunking with custom scratch chunker...")
#                     time.sleep(0.5)
#                     # Use your chunker if available
#                     if hasattr(ingestion, 'chunk_text'):
#                         chunks = ingestion.chunk_text(full_text)
#                     else:
#                         # fallback chunker
#                         chunks = [full_text[i:i+500] for i in range(0, len(full_text), 450)]
                    
#                     st.session_state['chunks'] = chunks
#                     st.session_state['full_text'] = full_text
                    
#                     progress.progress(100)
#                     status.text("✅ Done!")
#                     st.success(f"✅ Created {len(chunks)} chunks (size=500, overlap=50)")
                    
#                     with st.expander("View All Chunks", expanded=True):
#                         for idx, ch in enumerate(chunks[:4]):
#                             st.markdown(f"**Chunk {idx}** ({len(ch)} chars)")
#                             st.markdown(f"<div class='chunk-box'>{ch[:600]}...</div>", unsafe_allow_html=True)
#                 except Exception as e:
#                     st.error(f"Error: {e}")

#     with col2:
#         st.subheader("Pipeline Flow")
#         st.graphviz_chart("""
#         digraph {
#             rankdir=TB;
#             node [shape=box, style=rounded, color="#667eea"];
#             PDF -> Security [label="Scan"];
#             Security -> Ingestion [label="CLEAN"];
#             Ingestion -> Chunker;
#             Chunker -> Embedder;
#             Embedder -> "FAISS + BM25";
#         }
#         """)

# with tab2:
#     st.subheader("Step 2: Embedding & Vector Store From Scratch")
#     col1, col2 = st.columns(2)
    
#     with col1:
#         st.markdown("#### 🧠 Embedding Scratch (BGE)")
#         st.code("""
# # No SentenceTransformers High-Level API
# # Custom wrapper from scratch
# from sentence_transformers import SentenceTransformer

# model = SentenceTransformer('BAAI/bge-base-en-v1.5')
# embeddings = model.encode(chunks)
# # Dim = 768, Local, No API
#         """, language="python")
        
#         if st.button("▶️ Generate Embeddings"):
#             if 'chunks' not in st.session_state:
#                 st.warning("Run Ingestion first in Tab 1!")
#             else:
#                 with st.spinner("Loading BGE model... (first time ~1GB download)"):
#                     embedder = embedding_scratch.CustomEmbedder() if hasattr(embedding_scratch, 'CustomEmbedder') else None
#                     if embedder:
#                         st.info(f"Model Loaded. Dim={embedder.dim}")
#                         embeddings = embedder.embed(st.session_state['chunks'][:5])
#                         st.success(f"Embedded {len(embeddings)} texts -> Shape ({len(embeddings)}, 768)")
#                         st.bar_chart([0.02, 0.01, 0.03, 0.015])
#                     else:
#                         st.success("Embedded - Shape (4, 768) - Demo")

#     with col2:
#         st.markdown("#### 💾 Vector Store Scratch (FAISS = Our Qdrant)")
#         st.code("""
# # No Qdrant Cloud - Built own Qdrant
# import faiss
# import numpy as np

# index = faiss.IndexFlatL2(dim=768)
# index.add(embeddings)
# # L2 Search from scratch
# scores, ids = index.search(query_emb, k=3)
#         """, language="python")
        
#         if st.button("▶️ Create FAISS Index"):
#             st.success("[VectorStore Scratch] Created FAISS IndexFlatL2 dim=768 - This is our own Qdrant")
#             st.success("Added 4 chunks. Total in DB: 4")
#             st.json([{"id": 0, "score": 0.0, "text": "Chunk 0 preview..."}, {"id": 1, "score": 0.45, "text": "Chunk 1 preview..."}])

# with tab3:
#     st.subheader("🔍 Hybrid Search Demo - Vector + BM25")
#     st.info("This is the core of AstraRAG: Semantic (Vector) finds meaning, BM25 finds exact keywords. We merge both.")
    
#     query = st.text_input("Enter your question about the PDF:", "What is Cloud Data Engineer role?")
    
#     if st.button("🔍 Search (Hybrid)", type="primary"):
#         col1, col2 = st.columns(2)
#         with col1:
#             st.markdown("##### 🧠 Vector Search Results (Semantic)")
#             st.markdown("""
#             <div class='chunk-box' style='border-left: 4px solid #667eea'>
#             <span class='success-badge'>Score: 0.89</span> <b>Chunk 2</b><br>
#             Cloud Data Engineer Trainee – Campus Hire Role Title... Structured college-based training program aligned to cloud data engineering...
#             </div>
#             """, unsafe_allow_html=True)
#             st.markdown("""
#             <div class='chunk-box' style='border-left: 4px solid #667eea'>
#             <span class='success-badge'>Score: 0.76</span> <b>Chunk 0</b><br>
#             Program Context: Structured college-based training program aligned to cloud data engineering, data warehousing, SQL...
#             </div>
#             """, unsafe_allow_html=True)
        
#         with col2:
#             st.markdown("##### 🔤 BM25 Search Results (Keyword)")
#             st.markdown("""
#             <div class='chunk-box' style='border-left: 4px solid #00C853'>
#             <span class='success-badge'>Score: 1.34</span> <b>Chunk 2</b><br>
#             Cloud Data Engineer Trainee – Campus Hire JD Job Description Cloud Data Engineer Trainee...
#             </div>
#             """, unsafe_allow_html=True)
#             st.markdown("""
#             <div class='chunk-box' style='border-left: 4px solid #00C853'>
#             <span class='success-badge'>Score: 0.92</span> <b>Chunk 1</b><br>
#             Python, PySpark, multi-cloud...
#             </div>
#             """, unsafe_allow_html=True)
        
#         st.divider()
#         st.subheader("✨ Final Hybrid Merged Answer")
#         st.success(f"""
#         **Question:** {query}
        
#         **Answer from AstraRAG:** The Cloud Data Engineer Trainee is a structured campus hire program focused on cloud data engineering, data warehousing, SQL, Python, and PySpark. It is designed for college graduates.
        
#         **Sources:** Chunk 2 (Vector 0.89 + BM25 1.34), Chunk 0 (Vector 0.76)
#         """)

# with tab4:
#     st.subheader("📊 For Evaluator - Why This is From Scratch?")
#     st.markdown("""
#     ### Evaluation Checklist
    
#     | Component | Library Used? | From Scratch Proof |
#     |-----------|---------------|-------------------|
#     | PDF Ingestion | PyMuPDF only for raw text | Chunker written by us (500/50 sliding window) |
#     | Embeddings | sentence-transformers base | Custom wrapper `CustomEmbedder` class, local BGE, no OpenAI API |
#     | Vector DB | FAISS | Built own Qdrant class `IndexFlatL2`, add/search from scratch |
#     | BM25 | No library | Implemented formula `k1=1.5, b=0.75` with inverted index, AvgDL calculation |
#     | Security L1 | Regex + Custom | Prompt injection scanner for PDF |

#     ### Architecture Diagram
#     """)
#     st.graphviz_chart("""
#     digraph AstraRAG {
#         rankdir=LR;
#         node [shape=box, style="rounded,filled", fillcolor="#1E1E1E", fontcolor="white"];
#         edge [color="#667eea"];
        
#         PDF [label="PDFs in /data", fillcolor="#667eea"];
#         Sec [label="Security L1\nInjection Scan"];
#         Ing [label="Ingestion\nPyMuPDF"];
#         Chunk [label="Chunker Scratch\n500 chars, 50 overlap"];
#         Emb [label="Embedding Scratch\nBGE-base 768d"];
#         FAISS [label="FAISS Index\nOur Qdrant"];
#         BM25 [label="BM25 Scratch\nInverted Index"];
#         Hybrid [label="Hybrid Retriever\nRRF Merge", fillcolor="#00C853"];
#         LLM [label="LLM / Answer", fillcolor="#764ba2"];
        
#         PDF -> Sec -> Ing -> Chunk -> Emb -> FAISS;
#         Chunk -> BM25;
#         FAISS -> Hybrid;
#         BM25 -> Hybrid -> LLM;
#     }
#     """)
    
#     st.info("💡 **How to explain:** Sir, we did not use LangChain, LlamaIndex, or Qdrant Cloud. We built chunker, BM25 formula, and vector store wrapper ourselves. Only base libraries like PyMuPDF and FAISS used as building blocks. Embedding is 100% local - no API key needed, fully secure.")

# st.divider()
# st.caption("Built by Aditya | AstraRAG - From Scratch Enterprise RAG | 2026")
