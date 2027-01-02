import os
from dotenv import load_dotenv
from langsmith import traceable
load_dotenv()

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

from guardrails import (
    apply_input_guardrails,
    apply_output_guardrails
)


from prompts import RETRIEVAL_PROMPT

llm = ChatOpenAI(
    model="gpt-4o-mini",
    api_key=os.getenv("CHAT_API_KEY"),
    temperature=0
)

# ==========================================================
# INPUT GUARDRAIL
# ==========================================================

def input_guardrail_node(state):

    user_question = state["query"]

    result = apply_input_guardrails(
        user_question
    )

    # ------------------------------------------------------
    # BLOCKED
    # ------------------------------------------------------

    if not result["allowed"]:

        return {
            "guardrail_blocked": True,
            "guardrail_reason": result["reason"],
            "guardrail_message": result["message"],
            "input_pii_detected": False,
        }

    # ------------------------------------------------------
    # PASSED
    # ------------------------------------------------------

    return {
        "query": user_question,
        "current_query": result["text"],
        "guardrail_blocked": False,
        "guardrail_reason": result["reason"],
        "guardrail_message": "",
        "input_pii_detected": result["pii_detected"],
    }


# ==========================================================
# INPUT GUARDRAIL ROUTER
# ==========================================================

def route_after_input_guardrail(state):

    if state.get(
        "guardrail_blocked",
        False
    ):

        return "blocked"

    return "continue"


# ==========================================================
# BLOCKED RESPONSE
# ==========================================================

def guardrail_response_node(state):

    return {
        "answer": state.get(
            "guardrail_message",
            "I can't process this request."
        )
    }



#--------------------------\
#RETRIEVE DOCUMENTS
#--------------------------\
@traceable(
    name="Retrieve Documents",
    run_type="chain"
)
def retrieve_documents(state):

    query = state["current_query"]

    documents = state["documents"]

    document_list = ""

    for doc in documents:

        document_list += f"""

        Document:
        {doc['document_name']}

        Metadata:
        {doc['metadata']}
        """

    prompt = RETRIEVAL_PROMPT.format(
        query=query,
        documents=document_list
    )

    response = llm.invoke([
        HumanMessage(content=prompt)
    ])

    reasoning = response.content

    selected_docs = []

    for doc in documents:

        if doc["document_name"] in reasoning:

            selected_docs.append(doc)

    return {

        "retrieved_docs": selected_docs,

        "retrieval_reasoning": reasoning

    }

# ==========================================
# GRADE DOCUMENTS
# ==========================================

from prompts import GRADE_PROMPT

@traceable(
    name="Grade Retrieved Documents",
    run_type="chain"
)
def grade_documents(state):

    query = state["current_query"]

    retrieved_docs = state["retrieved_docs"]

    context = ""

    for doc in retrieved_docs:

        context += f"""

        DOCUMENT:
        {doc['document_name']}

        CONTENT:
        {doc['content'][:3000]}
        """

    prompt = GRADE_PROMPT.format(
        query=query,
        documents=context
    )

    response = llm.invoke([
        HumanMessage(content=prompt)
    ])

    grade = response.content.strip().lower()

    if "yes" in grade:
        grade = "yes"
    else:
        grade = "no"

    return {

        "retrieval_grade": grade

    }

# ==========================================
# REWRITE QUERY
# ==========================================

from prompts import REWRITE_PROMPT

@traceable(
    name="Rewrite Query",
    run_type="chain"
)
def rewrite_query(state):

    query = state["current_query"]

    prompt = REWRITE_PROMPT.format(
        query=query
    )

    response = llm.invoke([
        HumanMessage(content=prompt)
    ])

    rewritten_query = (
        response.content
        .strip()
    )

    return {

        "current_query": rewritten_query,
        "rewritten_query": rewritten_query

    }

# ==========================================
# GENERATE ANSWER
# ==========================================

from prompts import ANSWER_PROMPT

@traceable(
    name="Generate Final Answer",
    run_type="chain"
)
def generate_answer(state):

    query = state["current_query"]

    retrieved_docs = state["retrieved_docs"]

    context = ""

    for doc in retrieved_docs:

        context += f"""

        DOCUMENT:
        {doc['document_name']}

        CONTENT:
        {doc['content']}
        """

    prompt = ANSWER_PROMPT.format(
        query=query,
        context=context
    )

    response = llm.invoke([
        HumanMessage(content=prompt)
    ])

    return {
        "answer": response.content
    }

# ==========================================================
# OUTPUT GUARDRAIL
# ==========================================================

def output_guardrail_node(state):

    answer = state["answer"]

    result = apply_output_guardrails(
        answer
    )

    return {
        "answer": result["answer"],
        "output_pii_detected": result["pii_detected"],
        "output_safety_result": result["safety_result"],
    }
