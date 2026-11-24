"""FDA label Q&A — the Streamlit front end.

An HTTP client of the API only: it never imports src/. Locally it calls
API_URL with no token (the API runs as the default tenant). Behind the AWS
load balancer with Cognito sign-in, the load balancer passes the signed-in
user's access token in `x-amzn-oidc-accesstoken`; the UI forwards it to the
API, which verifies it.

    streamlit run apps/ui/app.py
"""

from __future__ import annotations

import os
import time

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
LABELS = [x.strip() for x in os.getenv("UI_LABELS", "keytruda,eliquis,xarelto").split(",") if x.strip()]
TIMEOUT = float(os.getenv("UI_TIMEOUT_SECONDS", "120"))
EXAMPLES = [
    "When should the ELIQUIS dose for nonvalvular atrial fibrillation be reduced?",
    "In ROCKET AF, what was the major bleeding hazard ratio for XARELTO versus warfarin?",
    "How should KEYTRUDA be modified for Grade 2 pneumonitis?",
    "What are the contraindications to KEYTRUDA?",
]

st.set_page_config(page_title="FDA label Q&A", page_icon="💊", layout="wide")


# ------------------------------------------------------------
# API
# ------------------------------------------------------------

def _headers() -> dict[str, str]:
    token = None
    try:
        token = st.context.headers.get("x-amzn-oidc-accesstoken")
    except Exception:
        pass
    token = token or os.getenv("API_TOKEN")
    return {"Authorization": f"Bearer {token}"} if token else {}


@st.cache_data(ttl=30, show_spinner=False)
def api_status() -> dict:
    try:
        r = requests.get(f"{API_URL}/ready", timeout=5)
        return r.json() | {"http": r.status_code}
    except Exception as exc:
        return {"status": "unreachable", "detail": str(exc), "http": None}


def ask(question: str, labels: list[str], top_k: int) -> dict:
    body: dict = {"question": question, "top_k": top_k}
    if labels and set(labels) != set(LABELS):
        body["document_ids"] = labels
    r = requests.post(f"{API_URL}/v1/chat", json=body, headers=_headers(), timeout=TIMEOUT)
    if r.status_code in (401, 403):
        raise PermissionError(r.json().get("detail", "not authorized"))
    r.raise_for_status()
    return r.json()


# ------------------------------------------------------------
# Rendering
# ------------------------------------------------------------

def source_line(c: dict) -> str:
    parts = [f"**[{c['marker']}] {c['document_id'].capitalize()}**", f"p. {c['page_no']}"]
    if c.get("section_ref"):
        parts.append(c["section_ref"] if not c["section_ref"][0].isdigit() else f"§ {c['section_ref']}")
    kind = {"image": "figure", "table_summary": "table", "table_rows": "table rows"}.get(c["content_type"])
    if kind:
        parts.append(kind)
    return " — ".join(parts)


def render(result: dict) -> None:
    if result["abstained"]:
        st.warning("**No answer from the labels.** " + (result.get("abstain_reason") or ""), icon="🚫")
        if result["answer"] and not result["answer"].startswith("I don't find enough"):
            st.markdown(result["answer"])
    else:
        st.markdown(result["answer"])

    meta = [f"{result['retrieval_ms'] / 1000:.1f} s retrieval"]
    if result["generation_ms"]:                     # a threshold refusal calls no model
        meta += [f"{result['generation_ms'] / 1000:.1f} s generation", result["model"]]
    if not result["abstained"]:
        meta.insert(0, ("✅ grounded" if result["grounded"] else "⚠️ not fully grounded")
                    + f" · citation coverage {result['citation_coverage']:.0%}")
    st.caption(" · ".join(meta))
    for note in result.get("degraded") or []:
        st.caption(f"ℹ️ {note}")

    if result["citations"]:
        with st.expander(f"Sources ({len(result['citations'])})", expanded=not result["abstained"]):
            for c in result["citations"]:
                st.markdown(source_line(c))
                # The chunk's first line repeats "label — p. N — § X"; the line above says it.
                st.caption(c["snippet"].split("\n\n", 1)[-1])


# ------------------------------------------------------------
# Page
# ------------------------------------------------------------

with st.sidebar:
    st.header("Settings")
    labels = st.multiselect("Labels", LABELS, default=LABELS, format_func=str.capitalize)
    top_k = st.slider("Sources given to the model", 3, 10, 6)
    status = api_status()
    st.divider()
    if status.get("status") == "ready":
        st.success("API ready", icon="🟢")
        if status.get("reranker") in (None, "none"):
            st.warning("The API has no reranker: answers are weaker and it never abstains.")
        if "stub" in str(status.get("embedder", "")):
            st.error("The API is using the hash-stub embedder: retrieval is meaningless.")
        st.caption(f"Reranker: {status.get('reranker')}  \nModel: {status.get('generator')}")
    else:
        st.error(f"API {status.get('status')}: {status.get('detail', '')}", icon="🔴")
    if st.button("Clear conversation"):
        st.session_state.history = []

st.title("FDA prescribing information Q&A")
st.caption("Answers come only from the FDA labels below, with a citation for every claim. "
           "For drug-information professionals — not medical advice.")

history = st.session_state.setdefault("history", [])
for question, result in history:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        render(result)

clicked = None
if not history:
    st.markdown("**Try a question**")
    cols = st.columns(2)
    for i, example in enumerate(EXAMPLES):
        if cols[i % 2].button(example, key=f"ex{i}", use_container_width=True):
            clicked = example

question = st.chat_input("Ask about dosing, safety, interactions, trial results…") or clicked
if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        started = time.perf_counter()
        try:
            with st.spinner("Searching the labels and writing a cited answer…"):
                result = ask(question, labels, top_k)
        except PermissionError as exc:
            st.error(f"Not authorized: {exc}. Sign in again.")
        except requests.RequestException as exc:
            st.error(f"The API did not answer ({exc}).")
        else:
            history.append((question, result))
            st.rerun()   # redraw from history: the examples give way to the conversation
