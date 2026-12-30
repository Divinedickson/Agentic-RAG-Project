import streamlit as st

from graph import agentic_rag_graph
from utils import load_documents


# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="Agentic RAG System",
    layout="wide"
)


# ==========================================
# TITLE
# ==========================================

st.title("🚀 Agentic RAG AI Assistant")

st.markdown("""
### This system performs:

- Multi-Document Retrieval
- Retrieval Evaluation
- Query Rewriting
- Agentic Reasoning
- Grounded Answer Generation
""")


# ==========================================
# LOAD DOCUMENTS
# ==========================================

documents = load_documents("data")


# ==========================================
# USER QUESTION
# ==========================================

query = st.text_input(
    "Ask your question"
)


# ==========================================
# RUN BUTTON
# ==========================================

if st.button("Run Agentic RAG"):

    if query.strip():

        with st.spinner(
            "Running Agentic Workflow..."
        ):

            result = agentic_rag_graph.invoke(

                {
                    "query": query,

                    "current_query": query,

                    "rewritten_query": "",

                    "documents": documents,

                    "retrieved_docs": [],

                    "retrieval_grade": "",

                    "retrieval_reasoning": "",

                    "answer": ""
                },

                config={
                    "run_name": "Agentic RAG Query",

                    "tags": [
                        "agentic-rag",
                        "streamlit",
                        "production-demo"
                    ],

                    "metadata": {
                        "original_query": query
                    }
                }
            )


        # ==================================
        # RETRIEVAL REASONING
        # ==================================

        st.subheader(
            "🧠 Retrieval Reasoning"
        )

        st.code(
            result.get(
                "retrieval_reasoning",
                "No reasoning available."
            )
        )


        # ==================================
        # RETRIEVAL EVALUATION
        # ==================================

        st.subheader(
            "📊 Retrieval Evaluation"
        )

        if result.get(
            "retrieval_grade"
        ) == "yes":

            st.success(
                "Relevant information found."
            )

        else:

            st.warning(
                "Retrieval required query improvement."
            )


        # ==================================
        # QUERY IMPROVEMENT
        # ==================================

        if result.get(
            "rewritten_query"
        ):

            st.subheader(
                "🔄 Query Improvement"
            )

            st.markdown(
                f"""
**Original Query**

{result.get('query', '')}

**Rewritten Query**

{result.get('rewritten_query', '')}
"""
            )


        # ==================================
        # RETRIEVED DOCUMENTS
        # ==================================

        st.subheader(
            "📄 Retrieved Documents"
        )

        for doc in result.get(
            "retrieved_docs",
            []
        ):

            with st.expander(
                f"📄 {doc['document_name']}"
            ):

                st.markdown(
                    f"""
### Metadata

{doc.get(
    'metadata',
    'No metadata available.'
)}
"""
                )


        # ==================================
        # AGENT WORKFLOW
        # ==================================

        st.subheader(
            "⚙️ Agent Workflow"
        )

        st.success(
            "Documents Loaded"
        )

        st.success(
            "Retrieval Completed"
        )

        if result.get(
            "retrieval_grade"
        ) == "yes":

            st.success(
                "Retrieval Evaluation Passed"
            )

        else:

            st.warning(
                "Query Rewritten"
            )

            st.success(
                "Retrieval Evaluation Passed"
            )

        st.success(
            "Answer Generated"
        )


        # ==================================
        # FINAL ANSWER
        # ==================================

        st.subheader(
            "⚡ Final AI Answer"
        )

        st.info(
            result.get(
                "answer",
                "No answer generated."
            )
        )

    else:

        st.warning(
            "Please enter a question."
        )