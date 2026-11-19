"""Create synthetic regression demo data without overwriting an existing file."""
import argparse
import csv
from pathlib import Path
from random import Random


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("demo_inputs/regression.csv"))
    args = parser.parse_args()
    rng = Random(42)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["area", "age", "district", "price"])
        for i in range(240):
            area, age = rng.uniform(500, 3000), rng.uniform(0, 40)
            district = ("north", "south", "east")[i % 3]
            price = 50000 + 100 * area - 700 * age + (15000 if district == "north" else 0) + rng.gauss(0, 5000)
            writer.writerow([area, age, district, price])
    print("Synthetic regression CSV:", args.output)


if __name__ == "__main__":
    main()
