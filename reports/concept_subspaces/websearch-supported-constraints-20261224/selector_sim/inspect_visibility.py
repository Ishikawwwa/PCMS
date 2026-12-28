"""Post-selection literal exposure of each direct answer in both paths' actor prompts."""
import json
import re

from decide import HERE, DIRECT, READER, read, save


def occurrences(obj, pattern, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from occurrences(v, pattern, (path+"."+k).strip("."))
    elif isinstance(obj, list):
        for i,v in enumerate(obj):
            yield from occurrences(v, pattern, path+f"[{i}]")
    elif isinstance(obj, str):
        match = pattern.search(obj)
        if match:
            yield dict(location=path, text=obj[max(0, match.start()-85):match.end()+85])


def first_match(folder, turn, pattern):
    count = 0
    for line in (folder / "author_calls.jsonl").read_bytes().splitlines():
        call = json.loads(line)
        if call["turn"] != turn:
            continue
        count += 1
        data = json.loads(call["messages"][-1]["content"])
        hits = list(occurrences(data, pattern))
        if hits:
            return dict(call=count, hits=hits)
    return None


def inspect():
    result = {}
    for task,record in read(HERE / "decisions.json")["cases"].items():
        v = record["evidence"]["direct"]
        pattern = re.compile(r"(?<!\w)" + re.escape(v) + r"(?!\w)", re.I)
        result[task] = {}
        for label, root, turn in (("direct", DIRECT, record["turn"]), ("reader", READER, 0)):
            folder = root / f"task-{task}"
            state = read(folder / f"step-{turn}.json")
            result[task][label] = dict(
                first_actor_prompt=first_match(folder, turn, pattern),
                documents=list(occurrences(state["docs"], pattern))[:3],
                cited=list(occurrences(state["citations"], pattern))[:3])
    return result


if __name__ == "__main__":
    save(HERE / "visibility.json", inspect())
