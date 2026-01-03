from pathlib import Path
from dotenv import load_dotenv
import re
from typing import List, Optional, Tuple

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

TENANT_ID = "bluehaven"
DATA_DIR = Path("Data")
INDEX_DIR = Path("Data/vectorstore/faiss_property")
PER_PROPERTY_INDEX = False

PROPERTY_ID_REGEX = re.compile(r"(BH-[A-Z]{3}-\d{3})", re.IGNORECASE)

DOC_TYPE_MAP = [
    ("property_overview", ["overview", "amenities", "essentials"]),
    ("checkin_arrival", ["checkin", "check-in", "arrival", "early"]),
    ("checkout_billing", ["checkout", "check-out", "billing", "invoice"]),
    ("restaurants_dining", ["restaurant", "dining", "menu", "bar", "grill"]),
    ("pool_gym_spa", ["pool", "gym", "fitness", "spa", "wellness"]),
    ("wifi_parking", ["wifi", "internet", "parking", "transport"]),
    ("troubleshooting", ["troubleshoot", "tv", "thermostat", "in-room", "ac"]),
    ("house_rules", ["house", "rules", "quiet", "conduct", "policy"]),
    ("local_guide", ["local", "nearby", "guide", "recommendations"]),
    ("emergency_safety", ["emergency", "safety", "security", "fire"]),
    ("support_escalation", ["support", "escalation", "contact", "directory"]),
    ("company_policy", ["company", "corporate", "bluehaven"]),
]

def infer_doc_type(filename: str) -> str:
    name = filename.lower().replace("_", " ").replace("-", " ")
    for doc_type, keys in DOC_TYPE_MAP:
        if any(k in name for k in keys):
            return doc_type
    return "general"

def extract_property_id(text: str) -> Optional[str]:
    m = PROPERTY_ID_REGEX.search(text)
    return m.group(1).upper() if m else None

def infer_property_info(folder_name: str) -> Tuple[Optional[str], str]:
    pid = extract_property_id(folder_name)
    prop_name = folder_name
    if pid and folder_name.upper().startswith(pid):
        prop_name = folder_name[len(pid):].lstrip("_- ")
    prop_name = prop_name.replace("_", " ").strip()
    return pid, prop_name

def is_company_file(path: Path) -> bool:
    s = str(path).lower()
    return ("company" in s) or ("bluehaven" in s) or ("corporate" in s)

def load_pdf_documents(data_dir: Path) -> List:
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir.resolve()}")

    pdf_paths = sorted(data_dir.rglob("*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError(f"No PDFs found under: {data_dir.resolve()}")
    
    all_docs = []

    for pdf_path in pdf_paths:
        loader = PyPDFLoader(str(pdf_path))
        docs = loader.load() 

        # Filter empty pages
        docs = [d for d in docs if d.page_content and d.page_content.strip()]

        # Determine scope + property metadata
        scope = "company" if is_company_file(pdf_path) else "property"
        folder_name = pdf_path.parent.name
        property_id, property_name = infer_property_info(folder_name)

        doc_type = infer_doc_type(pdf_path.name)

        for d in docs:
            d.metadata = d.metadata or {}

            # Keep your existing style: source + page
            d.metadata["source"] = pdf_path.name

            page = d.metadata.get("page", None)
            d.metadata["page"] = int(page) + 1 if page is not None else None

            # Add property assistant metadata
            d.metadata["tenant_id"] = TENANT_ID
            d.metadata["scope"] = scope
            d.metadata["property_id"] = property_id if scope == "property" else None
            d.metadata["property_name"] = property_name if scope == "property" else None
            d.metadata["doc_type"] = doc_type
            d.metadata["property_folder"] = folder_name

        all_docs.extend(docs)

    return all_docs

def clean_page_text(text: str) -> str:
    if not text:
        return ""

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00A0", " ")
    text = re.sub(r"\s+", " ", text)

    return text.strip()

def clean_documents(docs: List) -> List:
    for d in docs:
        d.page_content = clean_page_text(d.page_content or "")
    return docs


def chunk_documents(docs: List, chunk_size=1000, chunk_overlap=250) -> List:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=[" ● ", "\n\n", "\n", "• ", "- ", ". ", " ", ""],
    )
    return splitter.split_documents(docs)

def build_and_save_vectorstore(chunks: List, index_dir: Path):

    index_dir.mkdir(parents=True, exist_ok=True)

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = FAISS.from_documents(chunks, embeddings)

    vectorstore.save_local(str(index_dir))
    return vectorstore

if __name__ == "__main__":

    docs = load_pdf_documents(DATA_DIR)
    docs = clean_documents(docs)

    chunks = chunk_documents(docs, chunk_size=1000, chunk_overlap=250)

    # DEBUG: print sample chunks
    print("\n🔍 SAMPLE CHUNKS (first 5):\n")

    for i, c in enumerate(chunks[9:15], start=1):
        print(f"--- Chunk {i} ---")
        print(f"Property ID : {c.metadata.get('property_id')}")
        print(f"Property    : {c.metadata.get('property_name')}")
        print(f"Scope       : {c.metadata.get('scope')}")
        print(f"Doc Type    : {c.metadata.get('doc_type')}")
        print(f"Source      : {c.metadata.get('source')} (page {c.metadata.get('page')})")
        print(f"Text        : {c.page_content[:400]}...")
        print()

    print(f"Loaded {len(docs)} Document pages from {DATA_DIR}")
    print(f"Created {len(chunks)} chunks")

    missing_pid = sum(
        1 for c in chunks
        if c.metadata.get("scope") == "property" and not c.metadata.get("property_id")
    )
    company_chunks = sum(1 for c in chunks if c.metadata.get("scope") == "company")

    if missing_pid > 0:
        print(f"\n⚠️ WARNING: {missing_pid} property chunks missing property_id.")
        print("   Fix by ensuring folders start with IDs like BH-SBR-001_...")

    print("\nBuilding FAISS vectorstore...")
    vs = build_and_save_vectorstore(chunks, INDEX_DIR)

    print(f"✅ Saved FAISS index to: {INDEX_DIR.resolve()}")
    print(f"ℹ️ Company chunks indexed: {company_chunks}")


