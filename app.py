import streamlit as st
from rag_core import load_vectorstore, answer_question

# -----------------------------
# Page config
# -----------------------------
st.set_page_config(
    page_title="BlueHaven Guest Support",
    page_icon="🏨",
    layout="centered",
    initial_sidebar_state="expanded",
)

# -----------------------------
# Premium CSS (minimal + classy)
# -----------------------------
PREMIUM_CSS = """
<style>

/* Full dark background */
html, body, [data-testid="stApp"] {
    background-color: #0e0e10;
    color: #ffffff;
}

/* Centered narrow chat */
.block-container {
    max-width: 820px;
    padding-top: 1.2rem;
}

/* Remove Streamlit header space */
header[data-testid="stHeader"] {
    display: none;
}

/* Sidebar dark */
section[data-testid="stSidebar"] {
    background-color: #141417;
    border-right: 1px solid rgba(255,255,255,0.08);
}

/* Property title */
.bh-title {
    font-size: 28px;
    font-weight: 600;
    color: #ffffff;
    margin-bottom: 6px;
}

/* Subtitle (very subtle) */
.bh-subtitle {
    font-size: 13px;
    color: rgba(255,255,255,0.55);
    margin-bottom: 18px;
}

/* Chat input */
div[data-testid="stChatInput"] textarea {
    background-color: #1c1c20 !important;
    color: white !important;
    border-radius: 12px !important;
}

/* Assistant message */
div[data-testid="stChatMessage"] {
    background: transparent;
}

/* Expander */
div[data-testid="stExpander"] {
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 10px;
}

</style>
"""
st.markdown(PREMIUM_CSS, unsafe_allow_html=True)

# -----------------------------
# Property catalog (demo)
# Later: load this from JSON file
# -----------------------------
PROPERTIES = [
    {"property_id": "BH-SBR-001", "property_name": "StarBreeze Bay Resort"},
    {"property_id": "BH-HES-014", "property_name": "HarborPoint Executive Suites"},
]

PROPERTY_LABELS = [f'{p["property_name"]} ({p["property_id"]})' for p in PROPERTIES]
LABEL_TO_PROPERTY = {PROPERTY_LABELS[i]: PROPERTIES[i] for i in range(len(PROPERTIES))}

SUGGESTED_QUESTIONS = [
    "How do I check in?",
    "What time does the pool open and close?",
    "What is the Wi-Fi password?",
    "Is self-parking available?",
    "Show me the poolside bar menu",
    "What are check-out instructions?",
]

# -----------------------------
# Session state (per-user; prevents chat leakage)
# -----------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "selected_property_label" not in st.session_state:
    st.session_state.selected_property_label = PROPERTY_LABELS[0]

if "pending_user_msg" not in st.session_state:
    st.session_state.pending_user_msg = None

# -----------------------------
# Load vectorstore once (shared read-only; safe across users)
# -----------------------------
@st.cache_resource
def get_vs():
    return load_vectorstore()

vs = get_vs()

# -----------------------------
# Sidebar (clean)
# -----------------------------
with st.sidebar:
    st.markdown("### BlueHaven Demo")
    st.caption("Client-ready assistant • Document-grounded answers")

    selected_label = st.selectbox(
        "Property",
        options=PROPERTY_LABELS,
        index=PROPERTY_LABELS.index(st.session_state.selected_property_label),
    )

    debug_mode = st.toggle("Show debug", value=False)
    st.caption("Debug is for internal demos only.")

    st.divider()

    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pending_user_msg = None
        st.rerun()

# Enforce strict scope: property change clears chat (per-user only)
if selected_label != st.session_state.selected_property_label:
    st.session_state.selected_property_label = selected_label
    st.session_state.messages = []
    st.session_state.pending_user_msg = None
    st.rerun()

selected_property = LABEL_TO_PROPERTY[selected_label]
property_id = selected_property["property_id"]
property_name = selected_property["property_name"]

st.markdown(
    f"""
    <div class="bh-title">{property_name}</div>
    <div class="bh-subtitle">Guest support assistant · Document-grounded</div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------
# Render chat history
# -----------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# -----------------------------
# Input handling
# -----------------------------
typed = st.chat_input("Ask a question (e.g., “What are the valet parking charges?”)")

user_msg = typed or st.session_state.pending_user_msg
if user_msg:
    st.session_state.pending_user_msg = None

    # add user message
    st.session_state.messages.append({"role": "user", "content": user_msg})
    with st.chat_message("user"):
        st.markdown(user_msg)

    # assistant response
    with st.chat_message("assistant"):
        with st.spinner("Searching property documents..."):
            answer, cited_sources, retrieved_sources = answer_question(
                vs=vs,
                question=user_msg,
                property_id=property_id,
                property_name=property_name,
                mode="mmr",
                fetch_k=25,
                k=6,
                include_company=True,
                company_name="BlueHaven Property Management Group",
                assistant_model="gpt-4o-mini",
            )

        st.markdown(answer)

        # Sources (client-friendly)
        with st.expander("Sources", expanded=False):
            if cited_sources:
                for c in cited_sources:
                    st.markdown(f"- {c}")
            else:
                st.markdown("- (none)")

        # Debug (internal)
        if debug_mode:
            with st.expander("Debug: Retrieved context", expanded=False):
                if retrieved_sources:
                    for r in retrieved_sources:
                        st.markdown(f"- {r}")
                else:
                    st.markdown("- (none)")

    st.session_state.messages.append({"role": "assistant", "content": answer})
