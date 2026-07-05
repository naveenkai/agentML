"""Debate kernel-code assets — templates executed in the Jupyter kernel.

These are NOT LLM prompts: they are Python snippets the debate node runs in
the session kernel to (1) preflight that trained models + a test set exist,
(2) compute the head-to-head scoreboard, and (3) draw the comparison chart.
The debate *personas* (LLM prompts) live in `agent/prompts/debate.py`.

Used by: agent/pipeline.py :: _debate_inner
"""

# Preflight snippet: the debate is meaningful only if trained models and a
# held-out test set exist in the kernel. Printed sentinels are parsed by the node.
DEBATE_READINESS_CHECK = """
# === DEBATE: Preflight check ===
_ready = (
    'models' in dir() and isinstance(models, dict) and len(models) > 0
    and 'X_test' in dir() and 'y_test' in dir()
)
print("DEBATE_READY" if _ready else "DEBATE_NOT_READY")
if _ready:
    print("MODEL_COUNT:", len(models))
"""

# ── Test evaluation code template ──
EVAL_CODE_TEMPLATE = """
# === DEBATE: Head-to-Head Model Evaluation ===
import time
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np

all_results = {}

# Determine task type from y_test
is_classification = len(np.unique(y_test)) <= 20

for model_name, model in models.items():
    start = time.time()
    y_pred = model.predict(X_test)
    pred_time = time.time() - start

    if is_classification:
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        try:
            if hasattr(model, 'predict_proba'):
                y_prob = model.predict_proba(X_test)
                if y_prob.shape[1] == 2:
                    auc = roc_auc_score(y_test, y_prob[:, 1])
                else:
                    auc = roc_auc_score(y_test, y_prob, multi_class='ovr', average='weighted')
            else:
                auc = None
        except Exception:
            auc = None

        all_results[model_name] = {
            'accuracy': round(acc * 100, 2),
            'precision': round(prec * 100, 2),
            'recall': round(rec * 100, 2),
            'f1': round(f1 * 100, 2),
            'auc': round(auc * 100, 2) if auc else 'N/A',
            'pred_time_ms': round(pred_time * 1000, 1),
        }
    else:
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        all_results[model_name] = {
            'rmse': round(rmse, 4),
            'mae': round(mae, 4),
            'r2': round(r2 * 100, 2),
            'pred_time_ms': round(pred_time * 1000, 1),
        }

# Print results table
import pandas as pd
results_df = pd.DataFrame(all_results).T
results_df.index.name = 'Model'

# Add team labels
team_a_names = list(team_a_results['models'].keys()) if 'team_a_results' in dir() else []
team_b_names = list(team_b_results['models'].keys()) if 'team_b_results' in dir() else []
results_df['Team'] = results_df.index.map(
    lambda x: 'A' if x in team_a_names else ('B' if x in team_b_names else '?')
)

# Sort by primary metric
if is_classification:
    results_df = results_df.sort_values('f1', ascending=False)
else:
    results_df = results_df.sort_values('r2', ascending=False)

print("=" * 60)
print("DEBATE SCOREBOARD — All Models on Test Set")
print("=" * 60)
display(results_df)

# Store for debate arguments
debate_scoreboard = all_results
debate_is_classification = is_classification
"""

# ── Visualization code template ──
VIZ_CODE_TEMPLATE = """
# === DEBATE: Visual Comparison ===
import matplotlib.pyplot as plt
import numpy as np

model_names = list(debate_scoreboard.keys())
teams = []
for name in model_names:
    if name in team_a_names:
        teams.append('A')
    elif name in team_b_names:
        teams.append('B')
    else:
        teams.append('?')

colors = ['#3b82f6' if t == 'A' else '#f97316' for t in teams]

if debate_is_classification:
    metric = 'f1'
    metric_label = 'F1 Score (%)'
else:
    metric = 'r2'
    metric_label = 'R² Score (%)'

values = [debate_scoreboard[name].get(metric, 0) for name in model_names]
if any(isinstance(v, str) for v in values):
    values = [v if isinstance(v, (int, float)) else 0 for v in values]

fig, ax = plt.subplots(figsize=(12, 6))
bars = ax.barh(model_names, values, color=colors)

# Add value labels
for bar, val in zip(bars, values):
    ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
            f'{val}%', va='center', fontsize=10, fontweight='bold')

ax.set_xlabel(metric_label, fontsize=12)
ax.set_title('🥊 Model Debate Scoreboard — Agent A (blue) vs Agent B (orange)',
             fontsize=14, fontweight='bold')
ax.invert_yaxis()
plt.tight_layout()
plt.show()
"""
