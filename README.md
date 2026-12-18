# FinVariety AI

**Financial document intelligence, numerical analysis and automated reporting using Generative AI and Agentic AI.**

FinVariety AI is an end-to-end financial research portfolio project that combines retrieval-augmented generation (RAG), deterministic financial calculations and a LangGraph agent. It helps users investigate historical financial disclosures, compare company metrics and generate evidence-backed PDF reports through a Streamlit interface.

## Features

- Hybrid financial document retrieval using BM25, dense embeddings, ChromaDB and Cross-Encoder reranking.
- Gemini-powered document analysis with source quotations, structured responses and citation checks.
- LangGraph routing for document research, numerical questions, mixed requests and unsupported or ambiguous requests.
- Python-based financial calculations for Apple, Microsoft and Alphabet for fiscal years 2021–2023.
- Interactive financial comparisons and downloadable PDF reports.
- FastAPI backend and Streamlit frontend.
- Baseline versus expanded-evidence RAG experiments with separate development and held-out evaluations.

## Architecture

```mermaid
flowchart TD
    A[Streamlit UI] --> B[FastAPI]
    B --> C[LangGraph agent]
    C --> D[Document research]
    C --> E[Python financial tools]
    D --> F[BM25 + ChromaDB semantic search]
    F --> G[Cross-Encoder reranking]
    G --> H[Gemini structured generation]
    H --> I[Citation validation]
    E --> J[SEC financial metrics]
    I --> K[Combined response]
    J --> K
    K --> L[Streamlit results]
    K --> M[ReportLab PDF export]
```

Mixed requests can use both research branches. Unsupported or ambiguous requests are handled separately. The selected application configuration uses the baseline hybrid retrieval pipeline; expanded-evidence retrieval is retained as an experimental option.

## Data sources

| Dataset / artifact | Scope |
|---|---:|
| Original financial question-context pairs | 105,658 |
| Original training pairs | 98,590 |
| Original test pairs | 7,068 |
| Cleaned training pairs | 98,561 |
| Held-out evaluation pairs after exact-question overlap filtering | 7,035 |
| Unique training contexts | 4,905 |
| Indexed training chunks | 11,818 |
| Structured financial statement records | 9 company-year records |

**Text dataset:** [Sujet Financial RAG EN Dataset](https://huggingface.co/datasets/sujet-ai/Sujet-Financial-RAG-EN-Dataset), by Sujet AI, Allaa Boutaleb and Hamed Rahimi (2024). The dataset card labels it MIT and notes that original document copyright and terms must be respected. The questions are synthetically generated and may contain ambiguities or inaccuracies.

**Numerical data:** [SEC EDGAR APIs](https://www.sec.gov/search-filings/edgar-application-programming-interfaces). Historical company facts are used for financial statement extraction and calculation. Fiscal year-end dates differ between companies.

Raw datasets, processed passages, generated reports, local embeddings and vector indexes are deliberately excluded from the repository. Obtain data from its original sources and build the local artifacts before starting the application.

## Technology stack

| Layer | Technology |
|---|---|
| Language and analysis | Python 3.12, Pandas, NumPy, PyArrow |
| Embedding model | `BAAI/bge-small-en-v1.5` (384 dimensions) |
| Vector database | ChromaDB (cosine similarity) |
| Lexical retrieval | Rank-BM25 |
| Reranker | `cross-encoder/ms-marco-MiniLM-L6-v2` |
| LLM | Gemini via Google GenAI SDK |
| Agent workflow | LangGraph |
| Backend | FastAPI, Uvicorn, Pydantic |
| Frontend | Streamlit, Plotly |
| Reports | ReportLab, Matplotlib |

## Evaluation results

### Held-out retrieval benchmark (100 questions)

| Metric | BM25 | Hybrid + Cross-Encoder |
|---|---:|---:|
| Parent context Hit@1 | 31% | 34% |
| Parent context Hit@5 | 60% | 66% |
| Parent context Hit@10 | 71% | 76% |
| MRR@10 | 0.4302 | 0.4678 |
| Mean retrieval latency | 0.131 s | 7.754 s |

Reranking improved retrieval effectiveness at the cost of CPU latency. Retrieval hits do not measure generated answer accuracy.

### RAG answer evaluation

| Benchmark | Baseline | Expanded-evidence experiment |
|---|---:|---:|
| Initial held-out weighted correctness (10 questions) | 35.00% | Not tested |
| Development weighted correctness (6 questions) | 75.00% | 83.33% |
| Fresh held-out weighted correctness (6 questions) | 83.33% | 75.00% |
| Fresh held-out fully correct rate | 83.33% | 66.67% |
| Fresh held-out evidence support | 100% | 100% |
| Fresh held-out response validation | 100% | 100% |
| Fresh held-out mean tokens per evaluation | ~2,012 | ~6,080 |
| Fresh held-out mean response time | 15.58 s | 14.62 s |

The baseline was selected because it scored higher on the final paired benchmark with approximately 67% fewer tokens. This is a small-sample engineering decision, not proof of superior general accuracy. The initial and fresh benchmarks used different questions and should not be interpreted as a before/after accuracy improvement. The held-out comparisons used a temporary index containing both train and test document contexts; the application uses only the original training index. Questions and reference contexts were separated by exact-match checks, not a guarantee of absence of semantic overlap.

Answer correctness was scored through AI-assisted review (1 = correct, 0.5 = partial, 0 = incorrect). Appropriate abstentions may earn full credit. Evidence support includes justified abstentions. Citation validation checks source IDs and quotation matching, not complete factual entailment. Scores have not been independently human-verified.

### Agent and safety checks

| Check | Observed result |
|---|---:|
| Agent routing (first pass) | 7/8 |
| Numerical validation (first pass) | 3/4 |
| Agent routing after selective retest | 8/8 |
| Numerical validation after selective retest | 4/4 |
| Citation guardrail unit checks | 4/4 |
| Safety behavior checks | 4/4 |

These are limited scenario-based tests, not a security audit. Live API latency and availability vary.

## Project structure

```text
FinVariety_AI/
├── app/
│   ├── api.py
│   └── streamlit_app.py
├── src/
│   ├── retrieval.py
│   ├── rag_engine.py
│   ├── financial_tools.py
│   ├── agent.py
│   └── report_generator.py
├── notebooks/                 # 01–14: preparation, development, evaluation
├── assets/                    # Application screenshots
├── docs/                      # Supporting documentation
├── data/                      # Local data (generated/raw files excluded)
├── models/                    # Local embeddings and index (excluded)
├── reports/                   # Generated PDFs (excluded)
├── .streamlit/config.toml
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Local setup (Windows PowerShell)

After obtaining the source files, open a terminal in the project root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
Copy-Item .env.example .env
```

Set your own `GEMINI_API_KEY` and `SEC_USER_AGENT` in `.env`. Never commit this file. The dependency list is based on the development environment; installation in a clean environment has not yet been verified.

### Build local data and index

1. Obtain the train and test Parquet files from the linked dataset repository and place them in `data/raw/`, using the filenames expected by notebook 01.
2. Create the local `data/raw`, `data/processed`, `data/financial_reports`, `models` and `reports` directories if they are absent.
3. Use the existing virtual environment as your Jupyter kernel. Notebook tooling is needed separately if not installed (`python -m pip install jupyter ipykernel seaborn`). Update any hardcoded project paths to your own checkout.
4. Follow notebooks 01–06 for data preparation, embeddings and ChromaDB indexing, and notebook 09 for SEC financial data and metrics. Notebook 04 requires Gemini access for prompt experiments. Notebooks 07–08 and 10–14 document development, testing and evaluation; their full experiments are not necessary just to launch the application once all runtime artifacts exist.
5. Confirm that the local `data/processed/financial_chunks.parquet`, `data/processed/financial_metrics.parquet`, `models/embedding_config.json` and `models/chroma_db/` artifacts are available. Refer to the notebooks for any additional runtime artifacts. Model weights may be downloaded on first use.

A one-command data/index bootstrap and a clean-clone reproduction test have not yet been completed.

### Run the application

Terminal 1 (activated virtual environment, project root):

```powershell
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000
```

Terminal 2 (activated virtual environment, same project root):

```powershell
python -m streamlit run app/streamlit_app.py
```

- Streamlit: http://localhost:8501
- FastAPI interactive documentation: http://127.0.0.1:8000/docs
- Backend health: http://127.0.0.1:8000/health

### Example requests

- What was Apple's revenue in FY2023?
- Compare Microsoft's and Alphabet's net profit margins in FY2023.
- What cybersecurity risks and risk management practices does Alphabet disclose?
- Explain Alphabet's FY2023 net profit margin and discuss its disclosed business risks.

## Limitations and security

- This is a locally tested research prototype, not a live financial data feed or investment advisory service.
- The structured financial tools support three companies and FY2021–2023 only. Document research depends on the indexed passages and may abstain when evidence is missing.
- Expanded evidence can increase token cost and introduce irrelevant passages. Company recognition is heuristic, not verified company metadata filtering.
- The local application is designed for single-user use. Authentication, rate limiting, per-user report isolation and production security checks are needed before a public deployment.
- API keys, SEC contact information, raw financial documents and private notebook outputs must not be published. Review notebook outputs before sharing.

## Author

**Theiva A.** — B.Tech, Electronics and Communication Engineering, SASTRA Deemed University (2022–2026).

- [GitHub](https://github.com/Theiva-png)
- [Portfolio](https://theiva-png.github.io/)

*Educational project. Financial information is historical and may be incomplete. Not investment advice.*
