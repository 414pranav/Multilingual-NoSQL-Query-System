"""Streamlit frontend for the Multilingual NoSQL Query System."""

from __future__ import annotations

import os
from typing import Any

import pandas as pd
import requests
import streamlit as st


API_URL = st.secrets.get("API_URL", os.getenv("API_URL", "http://127.0.0.1:8000")).rstrip("/")

NAV_PAGES = ["Dashboard", "Query History", "Statistics", "Schema Explorer"]
MAX_LOAD_ALL_ROWS = 10000

EXAMPLE_QUESTIONS = [
    ("EN", "Show all students from Mumbai"),
    ("EN", "Find students whose attendance is below 75 percent"),
    ("EN", "What is the total fee collected from students?"),
    ("EN", "Give me the average attendance of each course"),
    ("MR", "मला मुंबईमधील सर्व विद्यार्थ्यांची माहिती दाखवा"),
    ("HI", "कितने छात्र मुंबई से हैं?"),
    ("Mixed", "Show students jinki fees pending hai"),
]

st.set_page_config(
    page_title="Multilingual NoSQL Query System",
    page_icon="🗄️",
    layout="wide",
)

if "access_token" not in st.session_state:
    st.session_state.access_token = None
if "username" not in st.session_state:
    st.session_state.username = ""
if "page" not in st.session_state:
    st.session_state.page = "Dashboard"
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "question_draft" not in st.session_state:
    st.session_state.question_draft = ""
if "auto_run_question" not in st.session_state:
    st.session_state.auto_run_question = False


def api_headers() -> dict[str, str]:
    token = st.session_state.access_token
    return {"Authorization": f"Bearer {token}"} if token else {}


def api_request(method: str, path: str, **kwargs):
    kwargs["headers"] = api_headers()
    kwargs.setdefault("timeout", 150)
    return requests.request(method, f"{API_URL}{path}", **kwargs)


def safe_error_detail(response: requests.Response, fallback: str) -> str:
    try:
        payload = response.json()
        detail = payload.get("detail", fallback)
        return detail if isinstance(detail, str) else str(detail)
    except ValueError:
        return response.text[:300] if response.text else fallback


def flatten_row(row: Any) -> Any:
    """Flatten one level of nested dicts (such as `$lookup` objects) for clean table display."""
    if not isinstance(row, dict):
        return {"value": row}
    flat: dict[str, Any] = {}
    for key, val in row.items():
        if isinstance(val, dict):
            for sub_key, sub_val in val.items():
                flat[f"{key}.{sub_key}"] = sub_val
        else:
            flat[key] = val
    return flat


def result_to_dataframe(data: dict[str, Any]) -> pd.DataFrame:
    rows = data.get("results")
    if not isinstance(rows, list) or not rows:
        return pd.DataFrame()
    flattened = [flatten_row(row) for row in rows]
    return pd.DataFrame(flattened)


def execute_question(question: str) -> None:
    # Clear the previous result before processing a new question.
    st.session_state.last_result = None

    with st.spinner("Understanding question, retrieving schema, and querying MongoDB..."):
        try:
            response = api_request(
                "POST",
                "/ask",
                json={"question": question.strip()}
            )

            if response.status_code == 200:
                st.session_state.last_result = response.json()

            elif response.status_code == 401:
                st.session_state.access_token = None
                st.error("Session expired. Please login again.")
                st.rerun()

            else:
                st.error(
                    safe_error_detail(
                        response,
                        "The query could not be processed."
                    )
                )

        except requests.RequestException:
            st.error(
                f"Cannot reach the backend API at {API_URL}. "
                "Please check the backend connection."
            )
def request_result_page(data: dict[str, Any], offset: int) -> dict[str, Any] | None:
    pagination = data.get("pagination") or {}
    try:
        response = api_request(
            "POST",
            "/ask/page",
            json={
                "plan": data.get("validated_plan", {}),
                "offset": offset,
                "limit": pagination.get("limit", 100),
            },
        )
        if response.status_code != 200:
            st.error(safe_error_detail(response, "Could not load query results page."))
            return None
        return response.json()
    except requests.RequestException:
        st.error("Cannot reach the backend while loading query results.")
        return None


def load_all_result_pages(data: dict[str, Any]) -> None:
    rows = list(data.get("results") or [])
    pagination = dict(data.get("pagination") or {})
    offset = int(pagination.get("offset", 0))
    limit = int(pagination.get("limit", 100))

    with st.spinner("Loading remaining result pages..."):
        while pagination.get("has_more") and len(rows) < MAX_LOAD_ALL_ROWS:
            offset += limit
            page_data = request_result_page(data, offset)
            if page_data is None:
                return
            new_rows = page_data.get("results") or []
            if not new_rows:
                break
            rows.extend(new_rows)
            pagination = page_data.get("pagination") or {}

    updated = dict(data)
    updated["results"] = rows[:MAX_LOAD_ALL_ROWS]
    updated["answer"] = updated["results"]
    updated["record_count"] = len(updated["results"])
    updated["all_results_loaded"] = not pagination.get("has_more")
    updated["all_results_truncated"] = bool(pagination.get("has_more"))
    updated["pagination"] = {
        **pagination,
        "enabled": False,
        "offset": 0,
    }
    st.session_state.last_result = updated
    st.rerun()


def login_page() -> None:
    st.title("Multilingual NoSQL Query System")
    st.caption("Ask college database questions in English, Marathi, Hindi, Hinglish, or mixed languages.")

    _, center, _ = st.columns([1, 1.5, 1])
    with center:
        with st.form("login_form"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Login", type="primary", use_container_width=True)

        if submitted:
            if not username or not password:
                st.warning("Enter both username and password.")
                return
            try:
                response = requests.post(
                    f"{API_URL}/auth/login",
                    json={"username": username, "password": password},
                    timeout=15,
                )
                if response.status_code == 200:
                    st.session_state.access_token = response.json()["access_token"]
                    st.session_state.username = username
                    st.session_state.page = "Dashboard"
                    st.rerun()
                else:
                    st.error(safe_error_detail(response, "Invalid username or password."))
            except requests.RequestException:
                st.error(f"Cannot connect to the backend at {API_URL}. Start FastAPI on port 8000.")


def logout() -> None:
    try:
        api_request("POST", "/auth/logout", timeout=5)
    except requests.RequestException:
        pass
    st.session_state.access_token = None
    st.session_state.username = ""
    st.session_state.last_result = None
    st.session_state.page = "Dashboard"
    st.rerun()


def sidebar() -> None:
    with st.sidebar:
        st.title("NoSQL AI")
        st.write(f"Signed in as **{st.session_state.username}**")
        current_idx = NAV_PAGES.index(st.session_state.page) if st.session_state.page in NAV_PAGES else 0
        page = st.radio("Navigation", NAV_PAGES, index=current_idx)
        st.session_state.page = page

        st.divider()
        st.caption("Supported Languages")
        st.write("English • मराठी • हिंदी ")

        st.divider()
        if st.button("Logout", use_container_width=True):
            logout()


def render_result(data: dict[str, Any]) -> None:
    st.divider()

    if data.get("needs_clarification"):
        st.warning(data.get("clarification") or "Please clarify your database question.")
        with st.expander("Query context"):
            st.write("Language:", data.get("detected_language", "unknown"))
            st.write("Plan source:", data.get("plan_source", "unknown"))
            st.write("Retrieved collections:", ", ".join(data.get("retrieved_collections", [])))
        return

    answer_text = data.get("answer_text")
    if answer_text:
        if data.get("answer_generation_status") == "generated":
            st.success(answer_text)
        else:
            st.info(answer_text)

    if data.get("explanation"):
        st.caption(f"Note: {data['explanation']}")

    pagination = data.get("pagination") or {}
    displayed_count = (
        len(data.get("results") or [])
        if pagination.get("enabled")
        else data.get("record_count", 0)
    )
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Collection", data.get("collection", "Unknown"))
    col2.metric("Query Type", data.get("query_type", "find").title())
    col3.metric("Records / Count", displayed_count)
    col4.metric("Language", str(data.get("detected_language", "en")).upper())
    elapsed = data.get("execution_time_ms")
    col5.metric("Time", f"{elapsed} ms" if elapsed is not None else "—")

    st.subheader("Results")
    df = result_to_dataframe(data)
    if not df.empty:
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.download_button(
            "Export CSV" if data.get("all_results_loaded") else "Export this page as CSV",
            df.to_csv(index=False).encode("utf-8"),
            file_name="query_results.csv",
            mime="text/csv",
        )
    else:
        st.info("No matching records found in MongoDB.")

    if data.get("all_results_truncated"):
        st.warning(f"Stopped after {MAX_LOAD_ALL_ROWS:,} rows for safety.")
    if pagination.get("enabled"):
        st.caption(
            f"Page {pagination.get('page', 1)} · {pagination.get('limit', 100)} rows per page."
        )
        previous_col, next_col, all_col = st.columns(3)
        if pagination.get("offset", 0) > 0 and previous_col.button(
            "Previous page",
            key="results_previous_page",
        ):
            page_data = request_result_page(
                data,
                max(0, pagination["offset"] - pagination["limit"]),
            )
            if page_data is not None:
                updated = dict(data)
                updated.update(page_data)
                updated["all_results_loaded"] = False
                updated["all_results_truncated"] = False
                st.session_state.last_result = updated
                st.rerun()
        if pagination.get("has_more") and next_col.button(
            "Next page",
            key="results_next_page",
        ):
            page_data = request_result_page(
                data,
                pagination["offset"] + pagination["limit"],
            )
            if page_data is not None:
                updated = dict(data)
                updated.update(page_data)
                updated["all_results_loaded"] = False
                updated["all_results_truncated"] = False
                st.session_state.last_result = updated
                st.rerun()
        if pagination.get("has_more") and all_col.button(
            f"Load all results (up to {MAX_LOAD_ALL_ROWS:,})",
            key="results_load_all",
        ):
            load_all_result_pages(data)
    elif data.get("all_results_loaded"):
        st.caption(f"All {len(data.get('results') or []):,} matching rows loaded.")

    with st.expander("Generated MongoDB Query & Pipeline"):
        st.json(data.get("generated_query", {}))
    with st.expander("RAG Schema Retrieval & Plan Details"):
        st.write("**Plan source:**", data.get("plan_source", "unknown"))
        st.write("**NLU source:**", data.get("nlu_source", "unknown"))
        st.write("**Retrieved collections:**", ", ".join(data.get("retrieved_collections", [])))
        st.write("**Semantic search hint:**", data.get("interpreted_question", ""))
        st.json(data.get("validated_plan", {}))


def dashboard() -> None:
    st.title("Natural Language Query Dashboard")
    st.caption(
        "Ask questions naturally about students, teachers, courses, "
        "attendance, fees, and exams."
    )

    # Example questions
    with st.expander("Try example questions"):
        cols = st.columns(2)

        for idx, (lang_tag, sample_q) in enumerate(EXAMPLE_QUESTIONS):
            if cols[idx % 2].button(
                f"[{lang_tag}] {sample_q}",
                key=f"ex_{idx}",
                use_container_width=True
            ):
                st.session_state.question_draft = sample_q
                st.session_state.auto_run_question = True
                st.rerun()

    # Run a question selected from examples or query history.
    if st.session_state.auto_run_question:
        q_to_run = st.session_state.question_draft.strip()

        st.session_state.auto_run_question = False
        st.session_state.question_draft = ""

        if q_to_run:
            execute_question(q_to_run)

        # Clear the input before creating the input widget.
        st.session_state.query_input = ""

    # Query input form
    with st.form("query_form", clear_on_submit=True):

        question = st.text_input(
            "Enter your question",
            placeholder="Example: show all students",
            key="query_input"
        )

        submit = st.form_submit_button(
            "Generate Query",
            type="primary",
            use_container_width=True
        )

    # Process a manually submitted question.
    if submit:
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            execute_question(question)

    # Display only the latest successful result.
    if st.session_state.last_result is not None:
        render_result(st.session_state.last_result)

def query_history() -> None:
    st.title("Query History")

    col_search, col_clear = st.columns([4, 1])
    search_term = col_search.text_input("Filter history", placeholder="Search past questions...")
    with col_clear:
        st.write("")
        st.write("")
        if st.button("Clear history", type="secondary", use_container_width=True):
            try:
                response = api_request("DELETE", "/history")
                if response.status_code == 200:
                    st.success("Query history cleared.")
                    st.rerun()
                else:
                    st.error(safe_error_detail(response, "Could not clear history."))
            except requests.RequestException:
                st.error("Cannot reach the backend.")

    try:
        response = api_request("GET", "/history")
        if response.status_code != 200:
            st.error(safe_error_detail(response, "Could not load history."))
            return
        records = response.json().get("history", [])
        if not records:
            st.info("No query history available yet.")
            return

        if search_term.strip():
            needle = search_term.strip().lower()
            records = [
                r for r in records
                if needle in str(r.get("question", "")).lower()
                or needle in str(r.get("collection", "")).lower()
            ]

        if records:
            df = pd.DataFrame(records)
            st.dataframe(df, use_container_width=True, hide_index=True)

            st.subheader("Re-run a previous query")
            recent_questions = [r.get("question", "") for r in records[:10] if r.get("question")]
            if recent_questions:
                chosen = st.selectbox("Select question", recent_questions)
                if st.button("Load & Run on Dashboard", type="primary"):
                    st.session_state.question_draft = chosen
                    st.session_state.auto_run_question = True
                    st.session_state.page = "Dashboard"
                    st.rerun()
        else:
            st.info("No history entries match your filter.")
    except requests.RequestException:
        st.error("Cannot reach the backend.")


def statistics() -> None:
    st.title("Database Statistics & System Status")

    try:
        health_resp = api_request("GET", "/health/details", timeout=10)
        if health_resp.status_code == 200:
            details = health_resp.json()
            s1, s2, s3 = st.columns(3)
            s1.metric("MongoDB", details.get("mongodb", "unknown").title())
            ollama = details.get("ollama", {})
            ollama_label = (
                f"{ollama.get('configured_model', 'n/a')} (Ready)"
                if ollama.get("reachable") and ollama.get("model_available")
                else ("Reachable (Model missing)" if ollama.get("reachable") else "Offline (Fallback)")
            )
            s2.metric("Ollama LLM", ollama_label)
            chroma = details.get("chromadb", {})
            s3.metric(
                "ChromaDB RAG",
                f"{chroma.get('status', 'unknown').title()} ({chroma.get('indexed_schemas', 0)} schemas)",
            )
    except requests.RequestException:
        st.warning("Could not load live component status.")

    st.divider()

    try:
        response = api_request("GET", "/stats")
        if response.status_code != 200:
            st.error(safe_error_detail(response, "Could not load statistics."))
            return
        stats = response.json()
        collection_names = ["students", "teachers", "courses", "attendance", "fees", "exams"]
        columns = st.columns(3)
        for index, name in enumerate(collection_names):
            columns[index % 3].metric(name.title(), f"{stats.get(name, 0):,}")
        st.metric("Query History Records", f"{stats.get('query_history', 0):,}")

        chart_df = pd.DataFrame({
            "Collection": [n.title() for n in collection_names],
            "Documents": [stats.get(n, 0) for n in collection_names],
        })
        st.subheader("Collection Sizes")
        st.bar_chart(chart_df.set_index("Collection"))
    except requests.RequestException:
        st.error("Cannot reach the backend.")


def schema_explorer() -> None:
    st.title("Database Schema & RAG Explorer")
    st.caption("Live MongoDB field types, categorical values, and verified relationships used by the LLM planner.")

    if st.button("Re-sync Schemas into ChromaDB", type="secondary"):
        with st.spinner("Inspecting MongoDB and updating ChromaDB embeddings..."):
            try:
                sync_resp = api_request("POST", "/schema/sync", timeout=60)
                if sync_resp.status_code == 200:
                    st.success(
                        f"Synchronized {sync_resp.json().get('indexed_collections', 0)} schemas into ChromaDB."
                    )
                else:
                    st.error(safe_error_detail(sync_resp, "Schema sync failed."))
            except requests.RequestException:
                st.error("Cannot reach the backend.")

    try:
        resp = api_request("GET", "/schema", timeout=30)
        if resp.status_code != 200:
            st.error(safe_error_detail(resp, "Could not load schema metadata."))
            return
        payload = resp.json()
        for coll in payload.get("collections", []):
            with st.expander(f"{coll.get('collection', '')} — {coll.get('schema_source', 'canonical')}"):
                st.write(coll.get("description", ""))
                if coll.get("notes"):
                    st.info(coll["notes"])
                fields = coll.get("fields", {})
                if isinstance(fields, dict):
                    rows = []
                    for fname, meta in fields.items():
                        if isinstance(meta, dict):
                            rows.append({
                                "Field": fname,
                                "Type": meta.get("type", ""),
                                "Nullable": "Yes" if meta.get("nullable") else "No",
                                "Description": meta.get("description", ""),
                                "Sample Values": ", ".join(str(v) for v in meta.get("values", [])[:10]),
                            })
                    if rows:
                        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        st.subheader("Verified Relationships")
        rels = payload.get("relationships", [])
        if rels:
            rel_rows = [
                {
                    "From": f"{r['from']['collection']}.{r['from']['field']}",
                    "To": f"{r['to']['collection']}.{r['to']['field']}",
                    "Cardinality": r.get("cardinality", ""),
                    "Description": r.get("description", ""),
                }
                for r in rels
            ]
            st.dataframe(pd.DataFrame(rel_rows), use_container_width=True, hide_index=True)
    except requests.RequestException:
        st.error("Cannot reach the backend.")


if st.session_state.access_token is None:
    login_page()
else:
    sidebar()
    if st.session_state.page == "Dashboard":
        dashboard()
    elif st.session_state.page == "Query History":
        query_history()
    elif st.session_state.page == "Statistics":
        statistics()
    else:
        schema_explorer()
