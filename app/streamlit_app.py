"""FinVariety AI: local Streamlit client for the FastAPI backend."""
import os
import re

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

st.set_page_config(page_title="FinVariety AI", page_icon="📊", layout="wide")
API_URL = os.getenv("FINVARIETY_API_URL", "http://127.0.0.1:8000").rstrip("/")
PALETTE = {"Alphabet": "#38BDF8", "Apple": "#F59E0B", "Microsoft": "#2DD4BF"}
REPORT_NAME = re.compile(r"FinVariety_Report_[A-Za-z0-9_-]+\.pdf")


def api_json(path, payload=None):
    """Call the backend; avoid automatic retries on billable POST requests."""
    try:
        if payload is None:
            response = requests.get(API_URL + path, timeout=(5, 30))
        else:
            response = requests.post(API_URL + path, json=payload, timeout=(5, 180))
        response.raise_for_status()
        result = response.json()
        if not isinstance(result, dict):
            raise ValueError("Unexpected response format")
        return result
    except requests.Timeout as exc:
        raise RuntimeError("The backend timed out. A submitted request may still be running; check its terminal before retrying.") from exc
    except requests.HTTPError as exc:
        raise RuntimeError(f"Backend returned HTTP {exc.response.status_code}. Check the FastAPI terminal.") from exc
    except (requests.RequestException, ValueError) as exc:
        raise RuntimeError("Cannot read the backend response. Check FastAPI and its URL.") from exc


def fetch_pdf(filename):
    if not isinstance(filename, str) or not REPORT_NAME.fullmatch(filename):
        raise RuntimeError("Invalid report filename.")
    try:
        response = requests.get(f"{API_URL}/reports/{filename}", timeout=(5, 30))
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError("PDF download failed. Check the backend and try again.") from exc
    if not response.headers.get("Content-Type", "").startswith("application/pdf") or not response.content.startswith(b"%PDF-"):
        raise RuntimeError("The backend did not return a valid PDF header.")
    return response.content


def get_data(path):
    try:
        return api_json(path)
    except RuntimeError as exc:
        st.error(str(exc))
        return None


def format_financial(records, metrics):
    """Convert dollar amounts to billions, preserving nulls and other units."""
    df = pd.DataFrame(records).copy()
    for col, label in metrics.items():
        if col not in df:
            continue
        values = pd.to_numeric(df[col], errors="coerce")
        if label.endswith("(USD)"):
            df[col] = (values / 1e9).round(3)
        else:
            df[col] = values.round(4)
    labels = {k: v.replace("(USD)", "(USD billions)") for k, v in metrics.items()}
    labels.update({"company": "Company", "fiscal_year": "Fiscal year", "period_end": "Period end", "currency": "Currency"})
    return df.drop(columns=[c for c in df if c.endswith("source_url")], errors="ignore").rename(columns=labels)


def show_sources(records):
    urls = list(dict.fromkeys(row.get(key) for row in records for key in ("source_url", "previous_year_source_url") if row.get(key)))
    if urls:
        with st.expander("SEC filing references"):
            for url in urls:
                st.write(url)


def chart_metric(df, metric, metrics, kind="bar", key="chart"):
    label = metrics[metric].replace("(USD)", "(USD billions)")
    plot = df[["company", "fiscal_year", metric]].copy()
    plot[metric] = pd.to_numeric(plot[metric], errors="coerce")
    if plot[metric].notna().sum() == 0:
        st.info("This metric is unavailable for the selected period.")
        return
    if metrics[metric].endswith("(USD)"):
        plot[metric] = plot[metric] / 1e9
    plot["fiscal_year"] = plot["fiscal_year"].astype(str)
    args = dict(data_frame=plot, x="fiscal_year", y=metric, color="company", color_discrete_map=PALETTE,
                labels={"fiscal_year": "Fiscal year", "company": "Company", metric: label},
                category_orders={"fiscal_year": sorted(plot["fiscal_year"].unique())})
    if kind == "line":
        fig = px.line(**args, markers=True)
        fig.update_traces(connectgaps=False)
    else:
        fig = px.bar(**args, barmode="group")
    fig.update_layout(height=390, margin=dict(l=15, r=15, t=20, b=15), legend_title_text="Company")
    fig.update_yaxes(zeroline=True)
    st.plotly_chart(fig, use_container_width=True, key=key)


def remember_report(result):
    report = result.get("report")
    if report:
        name = report.get("filename")
        if isinstance(name, str) and REPORT_NAME.fullmatch(name):
            st.session_state.reports.setdefault(name, {"question": result.get("question", ""), "status": result.get("status"), "size_kb": report.get("size_kb"), "data": None})


def report_button(filename, key):
    entry = st.session_state.reports.get(filename)
    if entry is None:
        return
    if entry["data"] is None:
        if st.button("Prepare PDF download", key=f"prepare_{key}"):
            try:
                entry["data"] = fetch_pdf(filename)
            except RuntimeError as exc:
                st.error(str(exc))
    if entry["data"] is not None:
        st.download_button("Download PDF report", data=entry["data"], file_name=filename,
                           mime="application/pdf", key=f"download_{key}", on_click="ignore")


def render_answer(result, metrics, key):
    status = result.get("status", "unknown")
    route = result.get("route", "unknown")
    if status == "answered":
        st.success(f"Answered | Tool route: {route}")
    elif status == "partial":
        st.warning(f"Partial answer | Tool route: {route}. Some requested evidence is unavailable.")
    else:
        st.warning(f"Status: {status} | Tool route: {route}")
    if result.get("message"):
        st.write(result["message"])
    records = result.get("financial_results") or []
    if records:
        st.markdown("**Financial results — SEC filings and Python calculations**")
        st.dataframe(format_financial(records, metrics), hide_index=True, use_container_width=True)
        st.caption("Amounts in USD billions where indicated. Fiscal year-end dates can differ across companies. Blank values are unavailable, not zero.")
        show_sources(records)
    rag = result.get("rag_result") or {}
    if rag:
        st.markdown("**Document-based analysis**")
        if rag.get("status") == "answered" and rag.get("citation_validation") is True:
            st.write(rag.get("answer", ""))
            st.caption("Citation IDs and quotations passed validation; factual entailment is not independently guaranteed.")
            with st.expander("Supporting evidence and dataset sources"):
                lookup = {item["source_id"]: item for item in rag.get("sources", [])}
                for citation in rag.get("citations", []):
                    source = lookup.get(citation.get("source_id"), {})
                    st.write(f"Source {citation.get('source_id')}")
                    st.text(citation.get("quote", ""))
                    if source.get("context_id"):
                        st.caption(f"Dataset context: {source['context_id']}")
                    if source.get("chunk_id"):
                        st.caption(f"Chunk: {source['chunk_id']}")
        else:
            st.warning(f"Document analysis: {rag.get('status', 'unavailable')}. No validated answer is displayed.")
            if rag.get("status") == "insufficient_information":
                st.write(rag.get("answer", ""))
    if result.get("report_error"):
        st.warning(result["report_error"])
    if result.get("report"):
        name = result["report"].get("filename")
        if name in st.session_state.reports:
            report_button(name, key)
    with st.expander("Agent execution details"):
        for step in result.get("execution_trace", []):
            st.text(step)
        if result.get("total_time") is not None:
            st.write(f"Total execution time: {result['total_time']} seconds")
        if rag.get("total_tokens") is not None:
            st.write(f"RAG generation tokens: {rag['total_tokens']} (excludes routing)")


if "history" not in st.session_state:
    st.session_state.history = []
if "reports" not in st.session_state:
    st.session_state.reports = {}

with st.sidebar:
    st.title("FinVariety AI")
    st.caption("AGENTIC FINANCIAL INTELLIGENCE")
    page = st.radio("Workspace", ["Overview", "AI Financial Assistant", "Company Analysis", "Reports", "About & Architecture"])
    st.divider()
    st.caption("Historical research | Local prototype")
    try:
        health = api_json("/health")
        if health.get("status") == "healthy":
            st.success("Backend connected")
        else:
            st.warning("Backend not healthy")
    except RuntimeError:
        health = None
        st.error("Backend offline")
    st.caption("No live prices or personalized investment advice.")

st.title(page)
if health is None:
    st.info("Start FastAPI in a separate terminal, then refresh this page.")
    st.code("python -m uvicorn app.api:app --host 127.0.0.1 --port 8000", language="powershell")
    st.stop()

if page == "Overview":
    st.write("Explore historical financial statements, ask evidence-based questions and export research reports.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Original QA records", "105,658", help="Original source dataset, including test records; not all are indexed.")
    c2.metric("Indexed chunks", f"{health['indexed_chunks']:,}")
    c3.metric("Structured records", health["financial_records"])
    c4.metric("Structured companies", len(health["supported_companies"]))
    data = get_data("/financial-data")
    if data and data.get("records"):
        frame = pd.DataFrame(data["records"])
        st.subheader("Annual revenue trends")
        chart_metric(frame, "revenue", data["metrics"], kind="line", key="overview_revenue")
        st.caption("Historical SEC data. Each company has its own fiscal year-end date.")
    st.subheader("Research capabilities")
    a, b, c = st.columns(3)
    a.info("Document Q&A\n\nHybrid retrieval, reranking and Gemini generation.")
    b.info("Financial analysis\n\nDeterministic Python calculations from SEC data.")
    c.info("Report generation\n\nExport tables, charts and available evidence to PDF.")

elif page == "AI Financial Assistant":
    meta = get_data("/metadata")
    if meta is None:
        st.stop()
    st.caption("Each question is independent. Include company names, fiscal years and the requested metrics in each message.")
    st.caption("Numerical coverage: " + ", ".join(meta["companies"]) + " | " + ", ".join(map(str, meta["fiscal_years"])))
    make_report = st.checkbox("Generate a PDF with my next question", value=True)
    if st.button("Clear conversation"):
        st.session_state.history = []
        st.rerun()
    with st.expander("Example questions"):
        st.write("What was Apple's revenue in FY2023?")
        st.write("Compare the revenue, revenue growth and net profit margins of Apple, Microsoft and Alphabet in FY2023.")
        st.write("Which stock exchange lists Alphabet's Class A and Class C shares, and what are their trading symbols?")
    for index, result in enumerate(st.session_state.history):
        with st.chat_message("user"):
            st.text(result.get("question", ""))
        with st.chat_message("assistant"):
            render_answer(result, meta["supported_metrics"], f"history_{index}")
    question = st.chat_input("Ask a financial question", max_chars=2000)
    if question:
        if len(question.strip()) < 3:
            st.warning("Please enter a complete question.")
        else:
            with st.spinner("Analyzing your request..."):
                try:
                    result = api_json("/ask", {"question": question.strip(), "generate_report": make_report})
                    remember_report(result)
                    st.session_state.history.append(result)
                except RuntimeError as exc:
                    st.error(str(exc))
                else:
                    st.rerun()

elif page == "Company Analysis":
    data = get_data("/financial-data")
    if not data or not data.get("records"):
        st.stop()
    df = pd.DataFrame(data["records"])
    metrics = data["metrics"]
    companies = sorted(df["company"].unique().tolist())
    years = sorted(df["fiscal_year"].unique().tolist())
    left, right = st.columns(2)
    selected_companies = left.multiselect("Companies", companies, default=companies)
    selected_years = right.multiselect("Fiscal years", years, default=years)
    available_metrics = [metric for metric in metrics if metric in df.columns]
    selected_metrics = st.multiselect("Financial metrics", available_metrics, default=[m for m in ["revenue", "revenue_growth_pct", "net_profit_margin_pct"] if m in available_metrics], format_func=lambda m: metrics[m])
    if not selected_companies or not selected_years or not selected_metrics:
        st.info("Select at least one company, fiscal year and metric.")
        st.stop()
    subset = df[df["company"].isin(selected_companies) & df["fiscal_year"].isin(selected_years)].sort_values(["company", "fiscal_year"])
    if subset.empty:
        st.info("No records for these selections.")
        st.stop()
    columns = ["company", "fiscal_year", "period_end", "currency", *selected_metrics]
    display_df = format_financial(subset[columns].to_dict("records"), metrics)
    st.dataframe(display_df, hide_index=True, use_container_width=True)
    st.caption("FY2021 growth is unavailable because FY2020 is outside this dataset. The three companies have different fiscal year-end dates.")
    chart_choice = st.selectbox("Chart style", ["Grouped bar", "Line trend"])
    for metric in selected_metrics:
        st.subheader(metrics[metric])
        chart_metric(subset, metric, metrics, kind="line" if chart_choice == "Line trend" else "bar", key=f"company_{metric}")
    show_sources(subset.to_dict("records"))
    st.download_button("Download comparison CSV", data=display_df.to_csv(index=False).encode("utf-8"), file_name="finvariety_comparison.csv", mime="text/csv", on_click="ignore")
    st.caption("Dashboard exploration uses the read-only backend endpoint; it does not call Gemini.")

elif page == "Reports":
    st.write("Reports generated from the AI Financial Assistant in this browser session.")
    if not st.session_state.reports:
        st.info("No reports yet. Enable PDF generation in the AI Financial Assistant and submit a question.")
    for index, (filename, entry) in enumerate(reversed(list(st.session_state.reports.items()))):
        with st.container(border=True):
            st.write(entry["question"])
            st.caption(f"{filename} | {entry['size_kb']} KB | Status: {entry['status']}")
            if entry["status"] == "partial":
                st.warning("Partial report: not all requested evidence was available.")
            report_button(filename, f"library_{index}")
    st.caption("Closing or refreshing the browser session may clear this list. Generated files remain in the backend reports folder.")

else:
    st.subheader("System architecture")
    st.code("Streamlit UI → FastAPI → LangGraph router\n                           ├─ SEC / Python tools\n                           └─ BM25 + ChromaDB → Cross-Encoder → Gemini\n                           ↓\n                      ReportLab PDF", language="text")
    st.subheader("Development benchmark")
    st.dataframe(pd.DataFrame([{"Method": "Chunk BM25", "Hit@5 (%)": 44, "Hit@10 (%)": 50, "MRR@10": .3168}, {"Method": "Cross-Encoder pipeline", "Hit@5 (%)": 54, "Hit@10 (%)": 64, "MRR@10": .3865}]), hide_index=True, use_container_width=True)
    st.caption("50 additional development questions. These are reference-context retrieval scores, not answer accuracy.")
    st.write("Backend scenario tests: 3/4 initially; 4/4 after a single failed-case retest. Agent routing: 6/6 on initial development examples.")
    st.warning("Limitations: numerical data covers three companies in FY2021–2023. Document retrieval may miss evidence. Quote validation does not prove every claim. No live prices, persistent conversation memory, authentication or multi-user report isolation.")
    st.write("Built using Python, Pandas, BGE embeddings, ChromaDB, BM25, Cross-Encoder, Gemini, LangGraph, FastAPI, Streamlit, Plotly and ReportLab.")
