"""Export final questions and the pinned scorer's short answers for Outcomes."""

from .lab_trace import atomic_json
from .run_live import ROOT
from .websearch_env import DATA_SHA, ENV_SHA, STAGE


def export_gold(directory):
    # Keep the dashboard's forward-looking data outside experiment folders.
    # Both loaders verify the pinned release before reading/executing it.
    from .run_websearch import dataset
    from .websearch_env import load_source

    rows = dataset()
    extract = load_source().extract_exact_answer
    answers = {
        str(row["id"]): [extract(raw) for raw in row["answers"]] for row in rows
    }
    cache = directory / "concept-subspaces-references"
    cache.mkdir(exist_ok=True)
    if cache.resolve().parent != directory.resolve():
        raise ValueError("Invalid reference cache location")
    atomic_json(
        cache / "websearch.json",
        {
            "dataset_sha256": DATA_SHA,
            "search_env_sha256": ENV_SHA,
            "answers": answers,
            "final_questions": {str(row["id"]): row["questions"][-1] for row in rows},
        },
    )


if __name__ == "__main__" and (STAGE / "data.jsonl").is_file():
    export_gold(ROOT / "runs")
