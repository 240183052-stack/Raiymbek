# Bank Marketing — six-step logistic regression assignment
# Run in folder containing bank-full.csv



# ──────────────────────────────
import pandas as pd
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt
from pathlib import Path
from IPython.display import display

# Use the supplied starter code when bank-full.csv is in the working folder.
df = pd.read_csv("bank-full.csv", sep=";")
df["y"] = (df["y"] == "yes").astype(int)

# Keep Y and only these four predictors: never include duration.
data = df[["y", "balance", "campaign", "housing", "poutcome"]].copy()
assert set(data["y"].unique()) == {0, 1}
assert data.isna().sum().sum() == 0

counts = data["y"].value_counts().sort_index()
print(f"Total observations: {len(data):,}")
print(f"Y = 0 (no):  {counts[0]:,}")
print(f"Y = 1 (yes): {counts[1]:,}")
print(f"Share Y = 1: {data['y'].mean():.2%}")
print("Columns analyzed:", data.columns.tolist())


# ──────────────────────────────
fig, ax = plt.subplots(figsize=(7.6, 4.6))
ax.boxplot(
    [data.loc[data.y == 0, "balance"], data.loc[data.y == 1, "balance"]],
    tick_labels=["Y = 0 (no)", "Y = 1 (yes)"],
    showfliers=False,  # Hide outlier points for legibility; retain all rows in both models.
)
ax.set_title("Bank balance by term-deposit subscription")
ax.set_ylabel("Average yearly balance (EUR)")
ax.grid(axis="y", alpha=0.2)
fig.tight_layout()
fig.savefig("balance_boxplot.png", dpi=170, bbox_inches="tight")
plt.show()
print("Median balance by outcome (EUR):")
print(data.groupby("y")["balance"].median().to_string())


# ──────────────────────────────
X_simple = sm.add_constant(data[["balance"]])
model_simple = sm.Logit(data["y"], X_simple).fit(disp=False)
simple_table = model_simple.summary2().tables[1][["Coef.", "Std.Err.", "z", "P>|z|"]].copy()
simple_table["abs(z)>2"] = simple_table["z"].abs() > 2
display(simple_table)
print(f"Main X coefficient positive? {model_simple.params['balance'] > 0}")


# ──────────────────────────────
# Compute two probabilities by hand using the fitted coefficients.
beta_0 = model_simple.params["const"]
beta_1 = model_simple.params["balance"]
X_values = [0, 2000]  # euros
for x in X_values:
    z = beta_0 + beta_1 * x
    p_manual = np.exp(z) / (1 + np.exp(z))
    p_predict = float(model_simple.predict(pd.DataFrame({"const": [1.0], "balance": [x]})).iloc[0])
    print(f"balance = EUR {x:,.0f}: z = {z:.6f}; manual p = {p_manual:.6f}; predict p = {p_predict:.6f}")
    assert np.isclose(p_manual, p_predict)
print("Note: Both probabilities are fitted associations, not causal effects.")


# ──────────────────────────────
X_multi = pd.get_dummies(
    data[["balance", "campaign", "housing", "poutcome"]],
    drop_first=True,
    dtype=int,
)
X_multi = sm.add_constant(X_multi)
model_multi = sm.Logit(data["y"], X_multi).fit(disp=False)

multi_table = model_multi.summary2().tables[1][["Coef.", "Std.Err.", "z", "P>|z|"]].copy()
multi_table["abs(z)>2"] = multi_table["z"].abs() > 2
display(multi_table)
print("Predictors with |z| > 2:", ", ".join(multi_table.index[(multi_table["abs(z)>2"]) & (multi_table.index != "const")]))
print("Expected signs match?", {
    "balance (+)": model_multi.params["balance"] > 0,
    "campaign (-)": model_multi.params["campaign"] < 0,
    "housing_yes (-)": model_multi.params["housing_yes"] < 0,
    "poutcome_success (+)": model_multi.params["poutcome_success"] > 0,
})


# ──────────────────────────────
or_one_more_contact = np.exp(model_multi.params["campaign"])
or_extra_1000_euros = np.exp(1000 * model_multi.params["balance"])
or_prev_success = np.exp(model_multi.params["poutcome_success"])
print(f"One more campaign contact multiplies the odds of subscription by {or_one_more_contact:.4f} (approximately {(1-or_one_more_contact):.1%} lower odds), holding other predictors constant.")
print(f"EUR 1,000 more balance multiplies odds by {or_extra_1000_euros:.4f}, all else equal.")
print(f"Prior success vs failure multiplies odds by {or_prev_success:.4f}, all else equal.")


# ──────────────────────────────
predicted_prob = model_multi.predict(X_multi)
y_true = data["y"].to_numpy()

def threshold_results(threshold):
    predicted_class = (predicted_prob.to_numpy() >= threshold).astype(int)
    tp = int(((predicted_class == 1) & (y_true == 1)).sum())
    fp = int(((predicted_class == 1) & (y_true == 0)).sum())
    tn = int(((predicted_class == 0) & (y_true == 0)).sum())
    fn = int(((predicted_class == 0) & (y_true == 1)).sum())
    return {"Threshold": threshold, "Flagged (predict Y=1)": tp + fp,
            "Accuracy": (tp + tn) / len(y_true), "TP": tp, "FP": fp,
            "Recall": tp / (tp + fn)}

result05 = threshold_results(.5)
result02 = threshold_results(.2)
base_accuracy = (y_true == 0).mean()
print(f"Majority-class baseline accuracy: {base_accuracy:.2%} (always predict 0)")
results = pd.DataFrame([result05, result02]).set_index("Threshold")
display(results)
print(f"At threshold 0.5, model improvement over baseline: {(result05['Accuracy']-base_accuracy)*100:.2f} percentage points")
print(f"At threshold 0.2, number of ADDITIONAL people flagged: {result02['Flagged (predict Y=1)'] - result05['Flagged (predict Y=1)']:,}")
