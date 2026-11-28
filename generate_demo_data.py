import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Create clearly synthetic example transactions for a local demo.")
    parser.add_argument("--output", type=Path, default=Path("data/demo_transactions.csv"))
    parser.add_argument("--rows", type=int, default=500)
    args = parser.parse_args()
    if args.rows < 50:
        parser.error("--rows must be at least 50 to include enough examples for both labels.")

    rng = np.random.default_rng(42)
    amount = rng.lognormal(mean=4.0, sigma=1.0, size=args.rows)
    hour = rng.integers(0, 24, size=args.rows)
    account_age = rng.integers(1, 5000, size=args.rows)
    transaction_count = rng.poisson(3, size=args.rows)
    distance = rng.exponential(20, size=args.rows)
    international = rng.binomial(1, 0.08, size=args.rows)
    categories = rng.choice(
        ["groceries", "travel", "electronics", "fuel", "restaurant", "online"],
        size=args.rows,
    )
    logits = (
        -2.8
        + 0.012 * np.maximum(amount - 100, 0)
        + 0.09 * np.maximum(transaction_count - 4, 0)
        + 0.025 * np.maximum(distance - 30, 0)
        + 1.8 * international
        + 0.9 * (hour < 5)
        + 0.8 * (categories == "online")
    )
    probabilities = 1 / (1 + np.exp(-logits))
    labels = rng.binomial(1, probabilities)
    # Guarantee both labels exist in small but valid demo datasets.
    labels[0], labels[1] = 0, 1
    descriptions = np.where(
        labels == 1,
        rng.choice(["urgent wire transfer", "unrecognized online purchase", "cash withdrawal abroad"], args.rows),
        rng.choice(["grocery purchase", "monthly subscription", "local fuel payment"], args.rows),
    )
    data = pd.DataFrame(
        {
            "amount": amount.round(2),
            "transaction_hour": hour,
            "merchant_category": categories,
            "account_age_days": account_age,
            "transactions_last_24h": transaction_count,
            "distance_from_home_km": distance.round(2),
            "is_international": international,
            "description": descriptions,
            "is_fraud": labels,
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.output, index=False)
    print(f"Wrote {len(data)} synthetic demo transactions to {args.output}")


if __name__ == "__main__":
    main()
