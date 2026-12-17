import csv
from collections import Counter
from pathlib import Path

DATA_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "lpmc_for_llm_mode.csv"
)


def main():
    with DATA_PATH.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        columns = reader.fieldnames
        rows = list(reader)

    print(f"Data: {DATA_PATH}")
    print(f"Rows: {len(rows)}")
    print(f"Columns: {len(columns)}")

    print("\nExisting splits:")
    print(dict(Counter(row["source_split"] for row in rows)))

    print("\nChoice coding:")
    print(dict(Counter(
        (row["travel_mode"], row["true_choice"])
        for row in rows
    )))

    print("\nMissing cells:")
    print(sum(
        value is None or value.strip() == ""
        for row in rows
        for value in row.values()
    ))


if __name__ == "__main__":
    main()