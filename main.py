"""
Entrypoint file
Usage: python main.py <ModelClassName> <DatasetPath>
Example: python main.py MLP datasets/dataset.csv

Model Class should be defined in models directory and will be dynamically loaded

Results will be stored in results/experiment_logs.json
"""

import sys
import importlib
from utils.dataset_loader import load_dataset
from training.trainer import train_and_evaluate
from utils.logger import log_to_json

def main(model_class_name, dataset_path):
    # Load dataset
    X_train, X_test, y_train, y_test = load_dataset(dataset_path)

    # Dynamically import the model class
    module_name = f"models.{model_class_name.lower()}"
    module = importlib.import_module(module_name)
    model_class = getattr(module, model_class_name)

    # Instantiate model
    model = model_class(input_dim=X_train.shape[1], output_dim=1)

    # Train and evaluate
    metrics = train_and_evaluate(model, X_train, y_train, X_test, y_test)

    # Log results
    result = {
        "model": model_class_name,
        "dataset": dataset_path,
        "metrics": metrics
    }
    log_to_json(result)

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python main.py <ModelClassName> <DatasetPath>")
    else:
        main(sys.argv[1], sys.argv[2])
