import json
from .ranker import evaluate_suite

print(json.dumps(evaluate_suite(), indent=2))
