from data import synthetic
from explain import explain
from fairness import fairness
from models import train

X, y = synthetic()
r = train(X, y)
assert len(r["metrics"]) == 4 and len(r["X_test"]) == 250
assert not fairness(r, r["best"]).empty
assert len(explain(r, r["best"], r["X_test"].iloc[[0]])) == len(r["X_test"].columns)
print(r["metrics"].to_string(index=False))
print("Smoke test passed")
