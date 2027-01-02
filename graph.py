from langgraph.graph import (
    StateGraph,
    START,
    END
)

from state import AgentState

from nodes import (
    input_guardrail_node,
    route_after_input_guardrail,
    guardrail_response_node,
    retrieve_documents,
    grade_documents,
    rewrite_query,
    generate_answer,
    output_guardrail_node
)


# ==========================================================
# CONFIGURATION
# ==========================================================

MAX_REWRITES = 2


# ==========================================================
# RETRIEVAL DECISION
# ==========================================================

def decide_next_step(state):

    if state["retrieval_grade"] == "yes":

        return "generate_answer"

    # ------------------------------------------------------
    # Prevent infinite rewrite loops
    # ------------------------------------------------------

    if state.get(
        "rewrite_count",
        0
    ) >= MAX_REWRITES:

        return "generate_answer"

    return "rewrite_query"


# ==========================================================
# BUILD GRAPH
# ==========================================================

graph_builder = StateGraph(
    AgentState
)


# ==========================================================
# GUARDRAIL NODES
# ==========================================================

graph_builder.add_node(
    "input_guardrail",
    input_guardrail_node
)


graph_builder.add_node(
    "guardrail_response",
    guardrail_response_node
)


graph_builder.add_node(
    "output_guardrail",
    output_guardrail_node
)


# ==========================================================
# AGENTIC RAG NODES
# ==========================================================

graph_builder.add_node(
    "retrieve_documents",
    retrieve_documents
)


graph_builder.add_node(
    "grade_documents",
    grade_documents
)


graph_builder.add_node(
    "rewrite_query",
    rewrite_query
)


graph_builder.add_node(
    "generate_answer",
    generate_answer
)


# ==========================================================
# START
# ==========================================================

graph_builder.add_edge(
    START,
    "input_guardrail"
)


# ==========================================================
# INPUT GUARDRAIL ROUTING
# ==========================================================

graph_builder.add_conditional_edges(
    "input_guardrail",
    route_after_input_guardrail,
    {
        "blocked": "guardrail_response",
        "continue": "retrieve_documents"
    }
)


# ==========================================================
# BLOCKED REQUEST
# ==========================================================

graph_builder.add_edge(
    "guardrail_response",
    END
)


# ==========================================================
# RETRIEVAL FLOW
# ==========================================================

graph_builder.add_edge(
    "retrieve_documents",
    "grade_documents"
)


# ==========================================================
# CONDITIONAL RETRIEVAL ROUTING
# ==========================================================

graph_builder.add_conditional_edges(
    "grade_documents",
    decide_next_step,
    {
        "generate_answer": "generate_answer",
        "rewrite_query": "rewrite_query"
    }
)


# ==========================================================
# RETRY LOOP
# ==========================================================

graph_builder.add_edge(
    "rewrite_query",
    "retrieve_documents"
)


# ==========================================================
# ANSWER → OUTPUT GUARDRAIL
# ==========================================================

graph_builder.add_edge(
    "generate_answer",
    "output_guardrail"
)


# ==========================================================
# END
# ==========================================================

graph_builder.add_edge(
    "output_guardrail",
    END
)


# ==========================================================
# COMPILE GRAPH
# ==========================================================

agentic_rag_graph = graph_builder.compile()