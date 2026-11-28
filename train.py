import argparse
import json
from pathlib import Path

import pandas as pd

from app.modeling import save_models, train_models


def main() -> None:
    parser = argparse.ArgumentParser(description="Train fraud detection models from labeled transactions.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/historical_transactions.csv"),
        help="Path to a labeled transaction CSV.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/fraud_models.joblib"),
        help="Path for the trained model artifact.",
    )
    args = parser.parse_args()

    if not args.data.is_file():
        parser.error(f"Training data file not found: {args.data}")
    bundle, metrics = train_models(pd.read_csv(args.data))
    save_models(bundle, args.output)
    print(json.dumps({"model_artifact": str(args.output), "metrics": metrics}, indent=2))
    if bundle["text_model"] is None:
        print("Naive Bayes text model was not trained; add a non-empty description column with both labels.")


if __name__ == "__main__":
    main()
