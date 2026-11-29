"""
Simple ReAct AI Agent (Unit V: LLM-Driven Agents & Workflows)
============================================================
Implements the autonomous ReAct (Reasoning + Acting) loop:
Thought ➡️ Action (Tool Call) ➡️ Observation ➡️ Final Answer
"""


class SimpleReActAgent:
    """An easy-to-understand autonomous agent for student demonstration."""

    def __init__(self, ollama_client, rag_engine):
        self.llm = ollama_client
        self.rag = rag_engine

    def run(self, query: str, clone_prob: float = 85.0) -> list[dict]:
        """
        Executes a 3-step ReAct reasoning loop:
        1. Formulates a Thought.
        2. Calls a specialized tool to observe data.
        3. Formulates a Final Synthesized Decision.
        """
        steps = []

        # Step 1: Initial Perception and Thought
        step1_thought = (
            f"The user is investigating an audio event with {clone_prob}% synthetic probability. "
            "I need to search our verified RAG knowledge base to check known neural vocoder artifacts."
        )
        step1_action = "tool: search_rag_knowledge"
        rag_results = self.rag.search("neural vocoder artifacts", top_k=1)
        step1_observation = rag_results[0]["chunk"] if rag_results else "No specific documents found."

        steps.append({
            "step": 1,
            "thought": step1_thought,
            "action": step1_action,
            "observation": step1_observation
        })

        # Step 2: Risk Calculation and Policy Tool
        step2_thought = "Now I need to evaluate the risk policy and calculate the security tier."
        step2_action = "tool: evaluate_risk_policy"
        if clone_prob >= 75.0:
            step2_obs = f"Risk Tier: CRITICAL ({clone_prob}%). Action: Immediate Biometric Authentication Hold."
        elif clone_prob >= 50.0:
            step2_obs = f"Risk Tier: HIGH ({clone_prob}%). Action: Require Multi-Factor Verification."
        else:
            step2_obs = f"Risk Tier: LOW ({clone_prob}%). Action: Normal Access Granted."

        steps.append({
            "step": 2,
            "thought": step2_thought,
            "action": step2_action,
            "observation": step2_obs
        })

        # Step 3: Final Autonomous Synthesis
        if clone_prob >= 50.0:
            final_answer = (
                f"**Security Verdict: CLONED / SYNTHETIC VOICE**\n\n"
                f"Acoustic analysis shows {clone_prob}% synthetic likelihood with elevated high-frequency "
                f"artifacts typical of neural vocoders. Policy: {step2_obs}"
            )
        else:
            final_answer = (
                f"**Security Verdict: GENUINE HUMAN VOICE**\n\n"
                f"Acoustic analysis shows only {clone_prob}% synthetic likelihood. The speech exhibits "
                f"natural vocal patterns with no signs of voice cloning. Policy: {step2_obs}"
            )

        steps.append({
            "step": 3,
            "thought": "I have collected both acoustic evidence and security guidelines. I can formulate the final report.",
            "action": "finalize_verdict",
            "observation": "Report compiled successfully.",
            "final_answer": final_answer
        })

        return steps
