import json
import time

from src.query_router import route_query
from src.grounded_rag import GroundedRAG

from src.aggregation import (
    load_logs,
    load_numeric_facts,
    aggregate_logs
)

from src.inventory import (
    load_inventory,
    lookup_inventory
)


class RoutedRAG:

    def __init__(self, use_security=False):
        self.use_security = use_security

        self.rag = GroundedRAG(
            use_rewriting=False,
            use_security=use_security,
            use_policy_resolution=True
        )

        self.logs = load_logs()
        self.numeric_facts = load_numeric_facts()
        self.inventory = load_inventory()

    def answer(self, question):

        start = time.perf_counter()

        routing = route_query(question)

        selected_route = routing["route"]
        executed_route = selected_route

        structured_result = None
        fallback_used = False

        planning_latency = 0.0
        planning_input_tokens = 0
        planning_output_tokens = 0

        execution_start = time.perf_counter()

        if selected_route == "aggregation":

            structured_result = aggregate_logs(
                question,
                self.logs,
                self.numeric_facts
            )

        elif selected_route == "inventory":

            structured_result = lookup_inventory(
                question,
                self.inventory
            )

        if structured_result is not None:

            plan = structured_result["plan"]

            planning_latency = plan["planning_latency"]
            planning_input_tokens = plan[
                "planning_input_tokens"
            ]
            planning_output_tokens = plan[
                "planning_output_tokens"
            ]

        structured_latency = (
            time.perf_counter() - execution_start
            if structured_result is not None
            else 0.0
        )

        if (
            structured_result is not None
            and structured_result["supported"]
        ):

            result = {
                "answer": structured_result["answer"],
                "sources": structured_result["sources"],
                "retrieved_sources": structured_result["sources"],
                "retrieved_chunks": [],
                "retrieved_context": "",
                "context_tokens": 0,
                "retrieval_latency": 0.0,
                "generation_latency": 0.0,
                "total_input_tokens": 0,
                "total_output_tokens": 0,
                "is_abstention": False,

                "security_enabled": self.use_security,
                "injection_detected": False,
                "flagged_chunks": [],
                "flagged_chunk_count": 0
            }

        else:

            if selected_route != "rag":

                fallback_used = True
                executed_route = "rag"

            result = self.rag.answer(question)

        return {
            **result,

            "selected_route": selected_route,
            "executed_route": executed_route,
            "routing_reason": routing["reason"],
            "routing_fallback_used": routing[
                "routing_fallback_used"
            ],
            "routing_override_used": routing[
                "routing_override_used"
            ],
            "structured_fallback_used": fallback_used,

            "structured_result": structured_result,

            "routing_latency": routing["routing_latency"],
            "planning_latency": planning_latency,
            "structured_latency": structured_latency,

            "total_input_tokens": (
                result["total_input_tokens"]
                + routing["routing_input_tokens"]
                + planning_input_tokens
            ),

            "total_output_tokens": (
                result["total_output_tokens"]
                + routing["routing_output_tokens"]
                + planning_output_tokens
            ),

            "latency": time.perf_counter() - start
        }


if __name__ == "__main__":

    system = RoutedRAG(use_security=True)

    while True:

        question = input("\nQuestion: ")

        if question.lower() == "exit":
            break

        result = system.answer(question)

        print(json.dumps(result, indent=2))