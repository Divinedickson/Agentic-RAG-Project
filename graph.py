from langgraph.graph import (
    StateGraph,
    START,
    END
)

from state import AgentState

from nodes import (
    retrieve_documents,
    grade_documents,
    rewrite_query,
    generate_answer
)


# ==========================================
# DECISION FUNCTION
# ==========================================

def decide_next_step(state):

    if state["retrieval_grade"] == "yes":

        return "generate_answer"

    return "rewrite_query"


# ==========================================
# BUILD GRAPH
# ==========================================

graph_builder = StateGraph(
    AgentState
)

# Nodes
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

# Start Edge
graph_builder.add_edge(
    START,
    "retrieve_documents"
)

# Retrieval Flow
graph_builder.add_edge(
    "retrieve_documents",
    "grade_documents"
)

# Conditional Routing
graph_builder.add_conditional_edges(
    "grade_documents",
    decide_next_step,
    {
        "generate_answer": "generate_answer",
        "rewrite_query": "rewrite_query"
    }
)

# Retry Loop
graph_builder.add_edge(
    "rewrite_query",
    "retrieve_documents"
)

# End Edge
graph_builder.add_edge(
    "generate_answer",
    END
)

# Compile Graph
agentic_rag_graph = graph_builder.compile()