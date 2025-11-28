import json
import os

def log_to_json(data, file_path="results/experiment_logs.json"):
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    if os.path.exists(file_path):
        with open(file_path, "r") as f:
            logs = json.load(f)
    else:
        logs = []
    logs.append(data)
    with open(file_path, "w") as f:
        json.dump(logs, f, indent=4)
