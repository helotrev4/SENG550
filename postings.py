"""Prepare a stratified sample or upsert the source CSV into MongoDB."""
import argparse
import csv
import hashlib
import os
from collections import defaultdict
from datetime import datetime, timezone

def normalize(row):
    parts = row["date"].replace(",", "").split()
    date = datetime.strptime(" ".join(parts[:2]) + " " + row["Year"], "%b %d %Y").replace(tzinfo=timezone.utc)
    key = date.date().isoformat() + "\n" + " ".join(row["jobpost"].split())
    doc = {k: (v.strip() if v.strip() not in ("", "NA") else None)
           for k, v in row.items() if k != "_id"}
    doc.update(_id=hashlib.sha256(key.encode()).hexdigest(), date=date,
               Year=date.year, Month=date.month, IT=row["IT"].upper() == "TRUE")
    if "_id" in row and row["_id"] != doc["_id"]:
        raise ValueError("Posting ID mismatch")
    return doc

def make_sample(rows, output):
    groups = defaultdict(dict)
    for row in rows:
        doc = normalize(row)
        groups[doc["Year"], doc["IT"]].setdefault(doc["_id"], row)
    selected = []
    for (year, is_it), group in sorted(groups.items()):
        count = 4 + int(is_it and year in (2004, 2007, 2011, 2015))
        for key in sorted(group)[:count]:
            selected.append({"_id": key, **group[key]})
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=selected[0])
        writer.writeheader()
        writer.writerows(selected)
    print("Sample postings:", len(selected))

def ingest(rows, collection):
    from pymongo import MongoClient, UpdateOne
    with MongoClient(os.getenv("MONGODB_URI", "mongodb://localhost:27017"),
                     serverSelectionTimeoutMS=5000) as client:
        target = client.seng550[collection]
        batch = []
        inserted = matched = 0
        def flush():
            result = target.bulk_write(batch, ordered=True)
            batch.clear()
            return result.upserted_count, result.matched_count
        for row in rows:
            doc = normalize(row)
            key = doc.pop("_id")
            batch.append(UpdateOne({"_id": key}, {"$set": doc}, upsert=True))
            if len(batch) == 500:
                i, m = flush()
                inserted += i
                matched += m
        if batch:
            i, m = flush()
            inserted += i
            matched += m
        print("Inserted:", inserted, "Matched:", matched, "Collection total:", target.count_documents({}))

def load_kaggle_rows():
    try:
        from importlib import import_module
        kagglehub = import_module("kagglehub")
        KaggleDatasetAdapter = getattr(kagglehub, "KaggleDatasetAdapter")
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(
            "kagglehub is required. Install it with: pip install kagglehub"
        ) from exc

    df = kagglehub.dataset_load(
        KaggleDatasetAdapter.PANDAS,
        "udacity/armenian-online-job-postings",
        "online-job-postings.csv",
        pandas_kwargs={
            "dtype": str,
            "keep_default_na": False,
        },
    )

    print(f"Loaded {len(df):,} postings from Kaggle.")
    return df.to_dict(orient="records")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Prepare or import Armenian job postings from Kaggle."
    )
    parser.add_argument("mode", choices=["sample", "import"])
    parser.add_argument("--output", default="team_sample.csv")
    parser.add_argument("--collection", default="postings")
    args = parser.parse_args()

    rows = load_kaggle_rows()

    if args.mode == "sample":
        make_sample(rows, args.output)
    else:
        ingest(rows, args.collection)
