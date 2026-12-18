import json
import logging
import re

from pathlib import Path
from threading import Lock
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse

from pydantic import BaseModel, Field

from src.agent import FinVarietyAgent, METRICS
from src.report_generator import generate_financial_report


# Project configuration

PROJECT_ROOT = Path(__file__).resolve().parents[1]

REPORTS_DIR = PROJECT_ROOT / "reports"

REPORTS_DIR.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger("finvariety")


# Initialize the AI agent once at server startup

@asynccontextmanager
async def lifespan(app: FastAPI):

    print("Initializing FinVariety AI backend...")

    app.state.agent = FinVarietyAgent()

    app.state.execution_lock = Lock()

    print("FinVariety AI backend initialized successfully")

    yield

    print("FinVariety AI backend shutting down")


# Create FastAPI application

app = FastAPI(

    title="FinVariety AI",

    description=(
        "Intelligent Financial Document Analysis, "
        "Agentic AI and Automated Report Generation"
    ),

    version="1.0.0",

    lifespan=lifespan

)


# Define customer request structure

class FinancialRequest(BaseModel):

    question: str = Field(
        ...,
        min_length=3,
        max_length=2000
    )

    generate_report: bool = False


# Endpoint 1: Application information

@app.get("/")
def home():

    return {

        "application": "FinVariety AI",

        "version": "1.0.0",

        "description": "Agentic Financial Intelligence Platform",

        "documentation": "/docs"

    }


# Endpoint 2: Backend health check

@app.get("/health")
def health_check(request: Request):

    agent = request.app.state.agent

    return {

        "status": "healthy",

        "agent_initialized": True,

        "indexed_chunks":
            agent.rag.retriever.collection.count(),

        "financial_records":
            len(agent.financial_data),

        "supported_companies":
            agent.supported_companies,

        "supported_years":
            agent.supported_years

    }


# Endpoint 3: Supported financial data

@app.get("/metadata")
def get_metadata(request: Request):

    agent = request.app.state.agent

    return {

        "companies": agent.supported_companies,

        "fiscal_years": agent.supported_years,

        "supported_metrics": METRICS,

        "available_routes": [

            "rag",
            "numerical",
            "mixed",
            "clarify",
            "unsupported"

        ]

    }


# Endpoint 4: Ask a financial question

@app.post("/ask")
def ask_financial_question(

    payload: FinancialRequest,

    request: Request

):

    question = payload.question.strip()

    if len(question) < 3:

        raise HTTPException(

            status_code=422,

            detail="Please enter a valid financial question."

        )

    agent = request.app.state.agent

    try:

        with request.app.state.execution_lock:

            result = agent.ask(question)

            result["report"] = None

            result["report_error"] = None

            # Generate PDF only when requested

            if payload.generate_report:

                try:

                    report_path = generate_financial_report(
                        result
                    )

                    result["report"] = {

                        "filename": report_path.name,

                        "download_url": (
                            f"/reports/{report_path.name}"
                        ),

                        "size_kb": round(
                            report_path.stat().st_size / 1024,
                            2
                        )

                    }

                except ValueError:

                    result["report_error"] = (
                        "No usable financial evidence "
                        "is available to export."
                    )

                except Exception:

                    logger.exception(
                        "Report generation failed"
                    )

                    result["report_error"] = (
                        "The report could not be generated."
                    )

        return result

    except Exception:

        logger.exception(
            "Financial question processing failed"
        )

        raise HTTPException(

            status_code=500,

            detail=(
                "Unable to process the financial question. "
                "Please try again."
            )

        )


# Endpoint 5: Download a generated PDF

@app.get("/reports/{filename}")
def download_report(filename: str):

    valid_filename = re.fullmatch(

        r"FinVariety_Report_[A-Za-z0-9_-]+\.pdf",

        filename

    )

    if not valid_filename:

        raise HTTPException(

            status_code=400,

            detail="Invalid report filename."

        )

    report_path = (REPORTS_DIR / filename).resolve()

    if (

        report_path.parent != REPORTS_DIR.resolve()

        or not report_path.is_file()

    ):

        raise HTTPException(

            status_code=404,

            detail="Report not found."

        )

    return FileResponse(

        path=report_path,

        media_type="application/pdf",

        filename=filename

    )
@app.get("/financial-data")
def get_financial_data(request: Request):

    agent = request.app.state.agent

    df = agent.financial_data.copy()

    source_lookup = df.set_index(
        ["company", "fiscal_year"]
    )["source_url"].to_dict()

    df["previous_year_source_url"] = [

        source_lookup.get((company, year - 1))

        for company, year in zip(
            df["company"],
            df["fiscal_year"]
        )

    ]

    return {

        "records": json.loads(
            df.to_json(orient="records")
        ),

        "metrics": METRICS

    }