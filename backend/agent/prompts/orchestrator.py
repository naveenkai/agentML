"""End-of-run evaluation decision prompt.

After evaluation, one genuine LLM decision is made: is the model good enough
to finish, or should one earlier stage be revisited to improve it? This is the
prompt text for that call; the deterministic stage order lives in
`agent/routing.py` and the structured response schema in `agent/schemas_llm.py`.

Used by: agent/pipeline.py :: _evaluation_decision
"""

EVAL_DECISION_PROMPT = """You are the pipeline's final quality gate. An end-to-end ML run has just finished evaluation. Decide whether the trained model is good enough to ship, or whether ONE earlier stage should be revisited to improve it.

## Decision
- Prefer **complete**. Only revisit when the metrics are clearly weak or the evaluation flagged a concrete problem.
- Revisit **feature_engineering** when the issue is signal/features: accuracy near random chance, only a marginal lift over the baseline, or all models perform similarly poorly (the problem is the features, not the algorithm).
- Revisit **modeling** when the features look fine but algorithm choice / tuning hasn't been explored adequately.
- Never revisit preprocessing or eda from here — only 'feature_engineering' or 'modeling' are valid targets.
- Always cite the specific metric that drives your decision (e.g. "F1 is 0.58 vs 0.50 baseline — barely better than chance").

Be decisive: return `complete`, or `revisit` with a concrete target and reason.
"""
