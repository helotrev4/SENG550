'''
This file retreives the job postings from MongoDB, loads 
the extracted skills from the JSONL file, validates both
of the datasets, then joins then using stable posting IDs.
'''

import os
from pathlib import Path
import pandas as pd
from pymongo import MongoClient

# Determines the project root directory (each parent word moves up)
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Location of full extraction output
SKILLS_FILE = PROJECT_DIR / "full_skills.jsonl"

# Retrieves the required job posting fields from MongoDB
def load_postings():

    uri = os.getenv("MONGODB_URI","mongodb://localhost:27017")

    # PyMongo will time out after time seconds if can't connect
    with MongoClient(uri, serverSelectionTimeoutMS=5000) as client:

        database = client["seng550"]

        collection = database["postings"]

        postings = list(collection.find(
            {},
            {
                "_id": 1,
                "Title": 1,
                "Year": 1,
                "Month": 1,
                "IT": 1
            }
        ))

    return pd.DataFrame(postings)

# Loads extracted skills from full_skills.jsonl file.
def load_skills(file_path):

    # ensure posting IDs are treated as strings to match the other ones
    skills = pd.read_json(
        file_path,
        lines=True,
        dtype={"_id": str}
    )

    return skills

# Validates and joins postings with their extracted skills
def join_postings_and_skills(postings, skills):

    # Check for duplicate posting IDs
    if postings["_id"].duplicated().any():
        raise ValueError("Duplicate posting IDs detected.")

    # Check for duplicate skill extraction IDs
    if skills["_id"].duplicated().any():
        raise ValueError("Duplicate extraction IDs detected.")

    # Retrieve the unique IDs from both datasets
    posting_ids = set(postings["_id"])
    skill_ids = set(skills["_id"])

    # Identify any mismatched IDs
    missing_ids = posting_ids - skill_ids
    extra_ids = skill_ids - posting_ids

    # Ensure every posting has an extraction result
    if missing_ids or extra_ids:
        raise ValueError(
            f"ID mismatch: {len(missing_ids)} missing, "
            f"{len(extra_ids)} unexpected."
        )

    # Ensure that every extraction contains a valid skill list
    valid_skills = skills["skills"].apply(
        lambda value: isinstance(value, list)
        and all(isinstance(skill, str) for skill in value)
    )

    if not valid_skills.all():
        raise ValueError("Invalid skill lists detected.")

    # Join both datasets using their shared posting IDs
    merged = postings.merge(
        skills,
        on="_id",
        how="left",
        validate="one_to_one" # ensures posting ID corresponds to one extraction record
    )

    return merged

# Testing data loading and functions to integrate the tables
if __name__ == "__main__":

    # Load both data sources.
    postings = load_postings()
    skills = load_skills(SKILLS_FILE)

    print("Total MongoDB postings:", len(postings))
    print("Total extraction records:", len(skills))

    # Join and validate the datasets.
    merged = join_postings_and_skills(postings, skills)

    print("Total merged postings:", len(merged))

    # Count postings without extracted skills.
    empty_skills = merged["skills"].apply(len).eq(0).sum()

    print("Postings without extracted skills:", empty_skills)

    # Check historical date coverage.
    print("Earliest year:", merged["Year"].min())
    print("Latest year:", merged["Year"].max())

    print("\nFirst five merged postings:")
    print(merged.head())

    print("\nMerged DataFrame columns:")
    print(merged.columns.tolist())