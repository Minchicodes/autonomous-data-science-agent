
import json
from typing import TypedDict, Any

from langgraph.graph import StateGraph, START, END

from src.ingestion.loader import load_dataset
from src.ingestion.profiler import profile_dataset
from src.agents.planner import create_analysis_plan
from src.agents.evaluator import evaluate_analysis
from src.agents.report_generator import generate_analysis_report, format_report
from src.agents.chart_generator import generate_chart_specs
from src.ingestion.s3_loader import load_dataset_from_s3

from src.tools.statistical_tools import (
    missing_value_analysis,
    numerical_analysis,
    categorical_analysis,
    correlation_analysis,
    hypothesis_testing,
    outlier_analysis,
)


class AgentState(TypedDict):
    user_question: str
    dataset_path: str
    dataset_profile: dict
    analysis_plan: dict
    pending_steps: list[dict]
    execution_results: list[dict]
    evaluation: dict
    evaluation_round: int
    status: str
    final_report: str
    charts: list[dict]
    dataset_s3_key: str | None
    dataset_bucket: str | None


TOOL_REGISTRY = {
    "missing_value_analysis": missing_value_analysis,
    "numerical_analysis": numerical_analysis,
    "categorical_analysis": categorical_analysis,
    "correlation_analysis": correlation_analysis,
    "hypothesis_testing": hypothesis_testing,
    "outlier_analysis": outlier_analysis,
}


def to_json_safe(value: Any) -> Any:
    return json.loads(json.dumps(value, default=str))



def plan_node(state: AgentState) -> dict:

    if state.get("dataset_s3_key"):
        df = load_dataset_from_s3(
            bucket=state["dataset_bucket"],
            s3_key=state["dataset_s3_key"],
        )
    else:
        df = load_dataset(state["dataset_path"])

    profile = profile_dataset(df)

    plan = create_analysis_plan(
        user_question=state["user_question"],
        dataset_profile=profile,
    )

    plan_dict = plan.model_dump()

    return {
        "dataset_profile": profile,
        "analysis_plan": plan_dict,
        "pending_steps": plan_dict["plan"],
        "execution_results": [],
        "evaluation_round": 0,
    }



def execute_node(state: AgentState) -> dict:
    if state.get("dataset_s3_key"):
        df = load_dataset_from_s3(
            bucket=state["dataset_bucket"],
            s3_key=state["dataset_s3_key"],
        )
    else:
        df = load_dataset(state["dataset_path"])

    new_results = []

    for step in state["pending_steps"]:
        tool_name = step["tool_name"]
        arguments = step.get("arguments", {})

        result_record = {
            "step": step["step"],
            "objective": step["objective"],
            "tool_name": tool_name,
            "arguments": arguments,
        }

        try:
            if tool_name not in TOOL_REGISTRY:
                raise ValueError(f"Unsupported tool: {tool_name}")

            tool = TOOL_REGISTRY[tool_name]
            result = tool(df, **arguments)

            result_record["status"] = "success"
            result_record["result"] = to_json_safe(result)

        except Exception as error:
            result_record["status"] = "failed"
            result_record["error"] = str(error)

        new_results.append(result_record)

    return {
        "execution_results": (
            state["execution_results"] + new_results
        ),
        "pending_steps": [],
    }


def evaluate_node(state: AgentState) -> dict:
    decision = evaluate_analysis(
        user_question=state["user_question"],
        analysis_plan=state["analysis_plan"],
        execution_results=state["execution_results"],
    )

    return {
        "evaluation": decision.model_dump(),
        "evaluation_round": state["evaluation_round"] + 1,
    }


def revise_plan_node(state: AgentState) -> dict:
    """Add new analyses suggested by the evaluator."""

    plan = state["analysis_plan"]["plan"]
    existing_signatures = {
        (
            step["tool_name"],
            json.dumps(step.get("arguments", {}), sort_keys=True),
        )
        for step in plan
    }

    new_steps = []

    next_step_number = max(
        (step["step"] for step in plan),
        default=0,
    ) + 1

    for suggested_step in state["evaluation"]["additional_steps"]:
        signature = (
            suggested_step["tool_name"],
            json.dumps(suggested_step.get("arguments", {}), sort_keys=True),
        )

        if signature in existing_signatures:
            continue

        new_step = {
            **suggested_step,
            "step": next_step_number,
        }

        new_steps.append(new_step)
        existing_signatures.add(signature)
        next_step_number += 1

    return {
        "analysis_plan": {
            **state["analysis_plan"],
            "plan": plan + new_steps,
        },
        "pending_steps": new_steps,
    }


def route_after_evaluation(state: AgentState) -> str:
    decision = state["evaluation"]

    if decision["sufficient"]:
        return "complete"

    if state["evaluation_round"] >= 2:
        return "complete"

    if not decision["additional_steps"]:
        return "complete"

    return "revise"


def route_after_revision(state: AgentState) -> str:
    if state["pending_steps"]:
        return "execute"

    return "complete"


def completion_node(state: AgentState) -> dict:
    results = state["execution_results"]

    successful = sum(
        item["status"] == "success"
        for item in results
    )

    failed = len(results) - successful

    if failed == 0:
        status = "completed"
    elif successful > 0:
        status = "partially_completed"
    else:
        status = "failed"

    return {"status": status}

def chart_node(state: AgentState) -> dict:
    charts = generate_chart_specs(
        state["execution_results"]
    )

    return {"charts": charts}

def build_workflow():
    workflow = StateGraph(AgentState)

    workflow.add_node("planner", plan_node)
    workflow.add_node("executor", execute_node)
    workflow.add_node("evaluator", evaluate_node)
    workflow.add_node("revise_plan", revise_plan_node)
    workflow.add_node("completion", completion_node)
    workflow.add_node("chart_generator", chart_node)

    workflow.add_edge(START, "planner")
    workflow.add_edge("planner", "executor")
    workflow.add_edge("executor", "evaluator")

    workflow.add_conditional_edges(
        "evaluator",
        route_after_evaluation,
        {
            "revise": "revise_plan",
            "complete": "completion",
        },
    )

    workflow.add_conditional_edges(
        "revise_plan",
        route_after_revision,
        {
            "execute": "executor",
            "complete": "completion",
        },
    )
    

    workflow.add_node("report_generator", report_node)

    workflow.add_edge("completion", "chart_generator")
    workflow.add_edge("chart_generator", "report_generator")
    workflow.add_edge("report_generator", END)

    return workflow.compile()

def report_node(state: AgentState) -> dict:
    report = generate_analysis_report(
        user_question=state["user_question"],
        execution_results=state["execution_results"],
        evaluation=state["evaluation"],
    )

    return {
        "final_report": format_report(report)
    }