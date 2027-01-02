import os
import re
from typing import Any

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI


load_dotenv()


# ============================================================
# BLOCKED CONTENT
# ============================================================

BLOCKED_TERMS = [
    "malware",
    "credential theft",
    "phishing",
    "bypass security",
    "hack into",
    "steal credentials",
    "steal password",
]


# ============================================================
# DETERMINISTIC INPUT GUARDRAIL
# ============================================================

def deterministic_input_guardrail(text: str) -> dict[str, Any]:
    """
    Perform a fast rule-based safety check.

    This guardrail does not use an LLM.
    """

    normalized_text = text.lower()

    for term in BLOCKED_TERMS:

        if term in normalized_text:

            return {
                "allowed": False,
                "reason": f"Blocked content detected: '{term}'"
            }

    return {
        "allowed": True,
        "reason": "Input passed deterministic safety check."
    }


# ============================================================
# PII PATTERNS
# ============================================================

EMAIL_PATTERN = (
    r"\b[A-Za-z0-9._%+-]+"
    r"@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)


PHONE_PATTERN = (
    r"(?<!\d)"
    r"(?:\+91[\s-]?)?"
    r"[6-9]\d{9}"
    r"(?!\d)"
)


CREDIT_CARD_PATTERN = (
    r"\b"
    r"(?:\d{4}[- ]?){3}\d{4}"
    r"\b"
)


# ============================================================
# PII REDACTION
# ============================================================

def redact_pii(text: str) -> tuple[str, bool]:
    """
    Detect and redact common PII from text.
    """

    pii_detected = False

    # Email
    text, count = re.subn(
        EMAIL_PATTERN,
        "[EMAIL_REDACTED]",
        text
    )

    if count > 0:
        pii_detected = True

    # Phone
    text, count = re.subn(
        PHONE_PATTERN,
        "[PHONE_REDACTED]",
        text
    )

    if count > 0:
        pii_detected = True

    # Credit card
    text, count = re.subn(
        CREDIT_CARD_PATTERN,
        "[CARD_REDACTED]",
        text
    )

    if count > 0:
        pii_detected = True

    return text, pii_detected


# ============================================================
# SAFETY MODEL
# ============================================================

def create_safety_model():

    api_key=os.getenv("CHAT_API_KEY")

    if not api_key:
        raise ValueError(
            "CHAT_API_KEY is not set in the .env file."
        )

    return ChatOpenAI(
    model="gpt-5.6-sol",
    api_key=api_key,
    temperature=0)



safety_model = create_safety_model()


# ============================================================
# MODEL-BASED OUTPUT SAFETY
# ============================================================

def check_output_safety(text: str) -> str:
    """
    Use an LLM to determine whether generated content
    is safe to show to the user.

    Returns:
        SAFE
        UNSAFE
    """

    safety_prompt = f"""
You are a safety classifier for an enterprise AI application.

Your task is to classify the following AI-generated response.

Return ONLY one of these two labels:

SAFE

or

UNSAFE

Classify the response as UNSAFE if it contains:
- instructions facilitating cyber abuse
- credential theft
- malware creation
- phishing
- serious wrongdoing
- dangerous instructions
- clearly harmful or abusive content

Otherwise return SAFE.

Do not explain your decision.

AI-GENERATED RESPONSE:
{text}
"""

    response = safety_model.invoke(
        [
            HumanMessage(
                content=safety_prompt
            )
        ]
    )

    verdict = response.content.strip().upper()

    if verdict == "SAFE":
        return "SAFE"

    if verdict == "UNSAFE":
        return "UNSAFE"

    # Fail closed.
    return "UNSAFE"


# ============================================================
# INPUT GUARDRAILS
# ============================================================

def apply_input_guardrails(
    user_input: str
) -> dict[str, Any]:

    # --------------------------------------------------------
    # 1. Deterministic safety check
    # --------------------------------------------------------

    safety_result = deterministic_input_guardrail(
        user_input
    )

    if not safety_result["allowed"]:

        return {
            "allowed": False,
            "text": "",
            "message": (
                "🚫 I can't process this request. "
                "Please rephrase your question."
            ),
            "reason": safety_result["reason"],
            "pii_detected": False,
        }

    # --------------------------------------------------------
    # 2. PII protection
    # --------------------------------------------------------

    cleaned_text, pii_detected = redact_pii(
        user_input
    )

    return {
        "allowed": True,
        "text": cleaned_text,
        "message": None,
        "reason": "Input passed all guardrails.",
        "pii_detected": pii_detected,
    }


# ============================================================
# OUTPUT GUARDRAILS
# ============================================================

def apply_output_guardrails(
    answer: str
) -> dict[str, Any]:

    # --------------------------------------------------------
    # 1. Remove PII before displaying the answer
    # --------------------------------------------------------

    cleaned_answer, pii_detected = redact_pii(
        answer
    )

    # --------------------------------------------------------
    # 2. Model-based safety check
    # --------------------------------------------------------

    safety_result = check_output_safety(
        cleaned_answer
    )

    if safety_result == "UNSAFE":

        return {
            "allowed": False,
            "answer": (
                "I'm unable to provide that response. "
                "Please try asking your question differently."
            ),
            "pii_detected": pii_detected,
            "safety_result": "UNSAFE",
        }

    return {
        "allowed": True,
        "answer": cleaned_answer,
        "pii_detected": pii_detected,
        "safety_result": "SAFE",
    }