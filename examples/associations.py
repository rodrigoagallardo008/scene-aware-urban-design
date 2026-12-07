import argparse
import csv
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="Show the paper's scored associations for an anchor object.")
    parser.add_argument("anchor", help="An anchor object such as bench or tree")
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[1] / "data" / "paper-object-associations.csv"
    with source.open(encoding="utf-8-sig", newline="") as stream:
        rows = {r["Anchor Object"].strip().casefold(): r for r in csv.DictReader(stream)}
    anchor = args.anchor.strip().casefold()
    if anchor not in rows:
        parser.error("Choose an anchor from: " + ", ".join(sorted(rows)))
    for rank in range(1, 11):
        value = rows[anchor][f"Embedding {rank}"].strip()
        if value:
            print(f"{rank:2}. {value}")

if __name__ == "__main__":
    main()
