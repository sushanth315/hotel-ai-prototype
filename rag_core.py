from pathlib import Path
from dotenv import load_dotenv
from typing import List, Tuple, Optional

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

import re

load_dotenv()

INDEX_DIR = Path("Data/vectorstore/faiss_property")

# How many candidates to fetch from FAISS (then we filter by property_id)
DEFAULT_FETCH_K = 25

# Final number of docs to pass into prompt
DEFAULT_K = 6

DEFAULT_COMPANY_NAME = "BlueHaven Property Management Group"

def load_vectorstore(index_dir: Path = INDEX_DIR) -> FAISS:

    if not index_dir.exists():
        raise FileNotFoundError(
            f"Vectorstore directory not found: {index_dir.resolve()}\n"
            f"Did you run ingest.py and see '✅ Saved FAISS index'?"
        )
    
    embeddings = OpenAIEmbeddings(model = "text-embedding-3-small")

    return FAISS.load_local(
        str(index_dir),
        embeddings,
        allow_dangerous_deserialization=True
    )

def make_retriever(vs: FAISS, mode: str = "mmr", k: int = DEFAULT_FETCH_K):

    if mode == "mmr":

        return vs.as_retriever(
            search_type="mmr",
            search_kwargs={"k": k, "fetch_k": 40, "lambda_mult": 0.5}
        )
    
    return vs.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k}
    )

def _is_allowed_doc(
    d: Document,
    property_id: str,
    include_company: bool = True
) -> bool:
    
    scope = d.metadata.get("scope")
    pid = d.metadata.get("property_id")

    if scope == "property" and pid == property_id:
        return True

    if include_company and scope == "company":
        return True

    return False


def filter_docs_for_property(
    docs: List[Document],
    property_id: str,
    include_company: bool = True
) -> List[Document]:
    
    filtered = [d for d in docs if _is_allowed_doc(d, property_id, include_company)]

    return filtered

def format_context(docs: List[Document]) -> Tuple[str, List[str]]:
    blocks, citations, seen = [], [], set()

    for d in docs:
        src = d.metadata.get("source", "unknown")
        page = d.metadata.get("page", "?")
        cite = f"{src} p.{page}"

        if cite not in seen:
            seen.add(cite)
            citations.append(cite)

        blocks.append(f"[{cite}]\n{d.page_content}")

    return "\n\n---\n\n".join(blocks), citations


def build_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages([
        ("system",
         "You are a guest support assistant for {company_name}.\n"
         "You are currently helping a guest for ONE property only:\n"
         "- Property Name: {property_name}\n"
         "- Property ID: {property_id}\n\n"

         "Answer ONLY using the provided context.\n"
         "If the answer is not in the context, say: "
         "'I don't know based on the provided property documents. Please contact the Front Desk for help.'\n\n"

         "Be concise, factual, and guest-friendly.\n"
         "Do NOT make up details. Do NOT infer or speculate.\n"
         "Do not use words like suggests, likely, or implies.\n\n"

         "Escalation rules:\n"
         "- If the user asks about emergencies, medical issues, safety threats, fire, or crimes: "
         "tell them to call 911 and then contact the Front Desk.\n"
         "- If the user asks for refunds, compensation, or disputes charges: "
         "direct them to the Front Desk or Guest Relations Manager.\n"
         "- If the user asks to approve exceptions (waive fees, guarantee early check-in, extend late checkout): "
         "say you cannot approve and direct them to the Front Desk.\n\n"

         "Citations:\n"
         "- Every sentence MUST end with a citation like [file.pdf p.4].\n"
         "- Only cite pages that support that sentence.\n"
         "- Do not cite unrelated sources.\n"),
        ("human",
         "Question: {question}\n\n"
         "Context:\n{context}\n\n"
         "Answer:")
    ])

# Citation extraction
def extract_citations_from_answer(answer: str) -> List[str]:
    found = re.findall(r"\[([^\[\]]+)\]", answer)
    seen, out = set(), []
    for c in found:
        c = c.strip()
        if c and c not in seen:
            seen.add(c)
            out.append(c)
    return out

def answer_question(
    vs: FAISS,
    question: str,
    property_id: str,
    property_name: str,
    mode: str = "mmr",
    fetch_k: int = DEFAULT_FETCH_K,
    k: int = DEFAULT_K,
    include_company: bool = True,
    company_name: str = DEFAULT_COMPANY_NAME,
    assistant_model: str = "gpt-4o-mini"
) -> Tuple[str, List[str], List[str]]:
    
    non_guest_triggers = [
        "who are you", "are you chatgpt", "your name", "what are you", "tell me about yourself"
    ]

    q_lower = question.lower().strip()

    if any(t in q_lower for t in non_guest_triggers):
        answer = (
            f"I'm the customer support assistant for {property_name}. "
            f"I answer guest questions using the official documents for {property_name} only. "
            "Ask me about check-in/check-out, amenities, dining, Wi-Fi, parking, or property rules."
        )
        return answer, [], []
    
    emergency_triggers = ["emergency", "fire", "ambulance", "police", "bleeding", "unconscious", "attack", "gun", "threat"]

    if any(t in q_lower for t in emergency_triggers):
        answer = (
            "If this is an emergency, call 911 immediately. "
            "After contacting emergency services, please contact the Front Desk for assistance."
        )
        return answer, [], []
    
    retriever = make_retriever(vs, mode=mode, k=fetch_k)
    candidate_docs = retriever.invoke(question)

    filtered_docs = filter_docs_for_property(candidate_docs, property_id, include_company=include_company)

    if not filtered_docs:
        answer = "I don't know based on the provided property documents. Please contact the Front Desk for help."
        return answer, [], []
    
    docs_for_prompt = filtered_docs[:k]

    context, retrieval_citations = format_context(docs_for_prompt)

    llm = ChatOpenAI(model=assistant_model, temperature=0.5)
    prompt = build_prompt()

    response = llm.invoke(prompt.format_messages(
        question=question,
        context=context,
        company_name=company_name,
        property_id=property_id,
        property_name=property_name
    ))
    
    answer = response.content
    cited_sources = extract_citations_from_answer(answer)

    return answer, cited_sources, retrieval_citations

def assistant_name_for(property_name: str) -> str:
    return f"{property_name} Virtual Guest Assistant"
