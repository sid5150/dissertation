from __future__ import annotations


GERMAN_CREDIT_GRAPH_SCENARIOS = {
    "graph_1_baseline_capacity": {
        "description": "Baseline economic-capacity graph.",
        "edges": [
            ("age", "employment_since"),
            ("personal_status", "employment_since"),
            ("employment_since", "savings_status"),
            ("employment_since", "credit_amount"),
            ("savings_status", "credit_amount"),
            ("credit_amount", "installment_rate"),
        ],
    },
    "graph_2_savings_mediation": {
        "description": "Savings-centered mediation graph.",
        "edges": [
            ("age", "employment_since"),
            ("employment_since", "savings_status"),
            ("savings_status", "credit_amount"),
            ("savings_status", "installment_rate"),
            ("credit_amount", "installment_rate"),
        ],
    },
    "graph_3_parallel_indicators": {
        "description": "Parallel financial indicators graph.",
        "edges": [
            ("age", "employment_since"),
            ("employment_since", "savings_status"),
            ("employment_since", "credit_amount"),
            ("employment_since", "installment_rate"),
        ],
    },
}

