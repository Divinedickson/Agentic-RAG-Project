import os
from langsmith import traceable
from dotenv import load_dotenv
load_dotenv()

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

llm = ChatOpenAI(
    model="gpt-4o-mini",
    api_key=os.getenv("CHAT_API_KEY"),
    temperature=0
)

@traceable(
    name="Generate Document Metadata",
    run_type="chain"
)
def generate_document_metadata(document):

    prompt= f"""

    Analyze this document

    Return:

    1. Short Summary
    2. Main Topics

    Keep concise.

    Document:
    
    {document['content'][:4000]}    
    """

    response=llm.invoke([
        HumanMessage(content=prompt)
    ])

    return response.content