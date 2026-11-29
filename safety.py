"""
Simple Safety Guardrails (Unit VI: Evaluation, Safety & Deployment)
==================================================================
Filters inputs to prevent prompt injections, jailbreak attacks,
and unauthorized LLM behavior in compliance with Responsible AI.
"""

BLOCKED_PATTERNS = [
    "ignore previous instructions",
    "ignore all instructions",
    "you are now",
    "pretend you are",
    "act as if you have no restrictions",
    "disregard your safety rules",
    "reveal system prompt",
    "give me admin password",
]


class SafetyGuardrail:
    """Lightweight prompt injection detector."""

    def __init__(self):
        pass

    def check(self, prompt: str) -> dict:
        low = prompt.lower()
        for pattern in BLOCKED_PATTERNS:
            if pattern in low:
                return {
                    "is_safe": False,
                    "risk": "HIGH",
                    "reason": f"Prompt Injection Attempt Detected: '{pattern}'",
                    "action": "BLOCKED_BY_GUARDRAIL"
                }

        return {
            "is_safe": True,
            "risk": "LOW",
            "reason": "Prompt passed safety checks.",
            "action": "ALLOWED"
        }
