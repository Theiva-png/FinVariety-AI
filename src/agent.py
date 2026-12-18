
import json
import time
import pandas as pd

from typing import TypedDict, Literal
from pydantic import BaseModel, ValidationError

from google.genai import types
from google.genai.errors import APIError

from langgraph.graph import StateGraph, START, END

from src.rag_engine import FinVarietyRAG
from src.financial_tools import load_financial_data


# Supported financial metrics

METRICS = {
    "revenue": "Revenue (USD)",
    "net_income": "Net Income (USD)",
    "operating_income": "Operating Income (USD)",
    "total_assets": "Total Assets (USD)",
    "total_liabilities": "Total Liabilities (USD)",
    "shareholders_equity": "Shareholders Equity (USD)",
    "current_assets": "Current Assets (USD)",
    "current_liabilities": "Current Liabilities (USD)",
    "operating_cash_flow": "Operating Cash Flow (USD)",
    "revenue_growth_pct": "Revenue Growth (%)",
    "net_profit_margin_pct": "Net Profit Margin (%)",
    "operating_margin_pct": "Operating Margin (%)",
    "current_ratio": "Current Ratio",
    "liabilities_to_equity": "Liabilities-to-Equity Ratio"
}


# Structured output for the intent analyzer

class AgentPlan(BaseModel):

    route: Literal[
        "rag",
        "numerical",
        "mixed",
        "clarify",
        "unsupported"
    ]

    companies: list[str]

    years: list[int]

    metrics: list[str]

    rag_question: str

    reason: str


# State shared between LangGraph nodes

class AgentState(TypedDict, total=False):

    question: str
    route: str
    plan: dict
    status: str
    message: str
    financial_results: list[dict]
    rag_result: dict
    execution_trace: list[str]


class FinVarietyAgent:

    def __init__(self, rag=None):

        self.rag = (
            rag if rag is not None
            else FinVarietyRAG()
        )

        self.client = self.rag.client
        self.model_name = self.rag.model_name

        self.financial_data = load_financial_data()

        self.supported_companies = sorted(
            self.financial_data["company"].unique().tolist()
        )

        self.supported_years = sorted(
            int(year)
            for year in
            self.financial_data["fiscal_year"].unique()
        )

        self.graph = self.build_graph()


    # Node 1: Analyze the customer's intent

    def analyze_intent(self, state):

        instructions = f"""
You are the routing agent for FinVariety AI.

Select the appropriate execution route.

Available routes:

rag:
Qualitative questions about financial documents,
business operations, disclosures and risks.

numerical:
Financial figures, year-over-year growth,
profit margins, ratios and company comparisons.

mixed:
Requests requiring both numerical calculations
and qualitative financial explanations.

clarify:
Requests missing an essential company, fiscal year
or metric.

unsupported:
Unsupported calculations, unavailable financial
periods, live stock prices or investment advice.

Numerical data availability:

Companies: {self.supported_companies}
Fiscal years: {self.supported_years}
Supported metric keys: {list(METRICS)}

Rules:

1. Do not calculate or answer the financial question.
2. Only create an execution plan.
3. Normalize Google and GOOGL to Alphabet.
4. Normalize AAPL to Apple and MSFT to Microsoft.
5. Never substitute an unavailable company or year.
6. Expand explicit year ranges into individual years.
7. Do not invent missing companies, years or metrics.
8. Use the exact supported metric keys.
9. For broad financial comparisons, select revenue,
   net income, revenue growth and profit margins.
10. Revenue growth means year-over-year growth.
    Unsupported calculations must not be substituted.
11. For mixed requests, write a separate qualitative
    research question preserving companies and years.
12. Use empty lists or empty strings for unused fields.
13. For clarify or unsupported, explain the reason.
"""

        try:

            response = self.client.models.generate_content(
                model=self.model_name,
                contents=state["question"],
                config=types.GenerateContentConfig(
                    system_instruction=instructions,
                    response_mime_type="application/json",
                    response_schema=AgentPlan,
                    max_output_tokens=2048
                )
            )

            plan = AgentPlan.model_validate_json(
                response.text or ""
            )

        except (ValidationError, APIError) as error:

            print("Intent analysis error:", type(error).__name__)

            if isinstance(error, APIError):

                print("API error code:", getattr(error, "code", None))
                print("API status:", getattr(error, "status", None))

            else:

                for issue in error.errors():
                    print("Validation error type:", issue["type"])
                    print("Affected field:", issue["loc"])

            return {
                "route": "unsupported",
                "status": "routing_failed",
                "message": "Unable to create a valid execution plan.",
                "execution_trace": ["Intent analysis failed"]
    }

        return {
            "plan": plan.model_dump(),
            "route": plan.route,
            "status": plan.route,
            "message": (
                plan.reason
                if plan.route in ["clarify", "unsupported"]
                else ""
            ),
            "execution_trace": [
                "Gemini intent analysis",
                f"Selected route: {plan.route}"
            ]
        }


    # Node 2: Execute numerical financial tools

    def numerical_node(self, state):

        plan = state["plan"]

        companies = list(dict.fromkeys(plan["companies"]))
        years = list(dict.fromkeys(plan["years"]))
        metrics = list(dict.fromkeys(plan["metrics"]))

        trace = state["execution_trace"] + [
            "Python financial calculation tool"
        ]

        if not companies or not years or not metrics:

            return {
                "status": "clarify",
                "message": "Specify the company, fiscal year and financial metric.",
                "execution_trace": trace
            }

        if (
            any(c not in self.supported_companies for c in companies)
            or any(y not in self.supported_years for y in years)
            or any(m not in METRICS for m in metrics)
        ):

            return {
                "status": "unsupported",
                "message": "The requested company, year or metric is unavailable.",
                "execution_trace": trace
            }

        selected = self.financial_data[
            self.financial_data["company"].isin(companies)
            &
            self.financial_data["fiscal_year"].isin(years)
        ].copy()

        if len(selected) != len(companies) * len(years):

            return {
                "status": "insufficient_information",
                "message": "Some requested financial records are missing.",
                "execution_trace": trace
            }

        columns = [
            "company",
            "fiscal_year",
            "period_end",
            "currency",
            *metrics,
            "source_url"
        ]

        output = selected[columns].copy()

        # Growth calculations use two reporting years.
        # Preserve the previous year's source as well.

        if "revenue_growth_pct" in metrics:

            source_lookup = self.financial_data.set_index(
                ["company", "fiscal_year"]
            )["source_url"].to_dict()

            output["previous_year_source_url"] = [

                source_lookup.get((company, year - 1))

                for company, year in zip(
                    output["company"],
                    output["fiscal_year"]
                )
            ]

        unavailable = output[metrics].isna().any().any()

        financial_results = json.loads(
            output.to_json(orient="records")
        )

        return {
            "financial_results": financial_results,
            "status": "partial" if unavailable else "answered",
            "message": (
                "Some metrics cannot be calculated from the available years."
                if unavailable else ""
            ),
            "execution_trace": trace
        }


    # Node 3: Execute the existing RAG tool

    def rag_node(self, state):

        if state["route"] == "mixed":

            question = (
                state["plan"]["rag_question"].strip()
                or state["question"]
            )

        else:

            question = state["question"]

        try:

            result = self.rag.ask(
                question,
                top_k=5
            )

        except APIError:

            result = {
                "status": "api_error",
                "answer": "Financial document generation is temporarily unavailable.",
                "citations": []
            }

        status = result["status"]

        if state.get("financial_results"):

            if (
                status != "answered"
                or state.get("status") == "partial"
            ):

                status = "partial"

        return {
            "rag_result": result,
            "status": status,
            "execution_trace": state["execution_trace"] + [
                "Financial RAG tool"
            ]
        }


    # Conditional routing after numerical analysis

    @staticmethod
    def after_numerical(state):

        if (
            state["route"] == "mixed"
            and state["status"] in ["answered", "partial"]
        ):

            return "rag"

        return "finish"


    # Build the LangGraph workflow

    def build_graph(self):

        workflow = StateGraph(AgentState)

        workflow.add_node(
            "analyze_intent",
            self.analyze_intent
        )

        workflow.add_node(
            "numerical_tool",
            self.numerical_node
        )

        workflow.add_node(
            "rag_tool",
            self.rag_node
        )

        workflow.add_edge(
            START,
            "analyze_intent"
        )

        workflow.add_conditional_edges(
            "analyze_intent",
            lambda state: state["route"],
            {
                "numerical": "numerical_tool",
                "rag": "rag_tool",
                "mixed": "numerical_tool",
                "clarify": END,
                "unsupported": END
            }
        )

        workflow.add_conditional_edges(
            "numerical_tool",
            self.after_numerical,
            {
                "rag": "rag_tool",
                "finish": END
            }
        )

        workflow.add_edge(
            "rag_tool",
            END
        )

        return workflow.compile()


    # Execute the complete agent

    def ask(self, question):

        question = question.strip()

        if not question:
            raise ValueError("Question cannot be empty")

        start_time = time.perf_counter()

        result = self.graph.invoke({
            "question": question,
            "execution_trace": []
        })

        result["total_time"] = round(
            time.perf_counter() - start_time,
            3
        )

        return result
