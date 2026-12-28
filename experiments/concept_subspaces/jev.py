"""TypeSafe System One relevance judgments for one concept at a time."""

import json
import re

from constraint_memory.polza import ProviderError


JEV_MODEL = "typesafe/jev"
JEV_RESPONSE_MODELS = {JEV_MODEL, "typesafe/jev-1.14-20261014", "typesafe/jev-1.16-20261216"}


class JevRelevance:
    def __init__(self, client, trace, *, cache=False):
        self.client = client
        self.trace = trace
        self.cache = {} if cache else None

    def __call__(self, query, concept, records, *, question=None):
        scores = {}
        for start in range(0, len(records), 12):
            ids = list(records)[start:start + 12]
            template = question or (
                "Does evidence record {id} directly supply a fact needed to answer the query "
                "about this concept? Match the requested qualifiers. A mention alone is insufficient."
            )
            questions = {key: {"type": "noul", "instructions": template.format(id=key)}
                         for key in ids}
            payload = {"model": JEV_MODEL,
                       "state": {"query": query, "concept": concept,
                                 "evidence": {key: records[key] for key in ids}},
                       "questions": questions}
            if self.cache is not None:
                cache_key = json.dumps(payload, sort_keys=True, ensure_ascii=False)
                if cache_key in self.cache:
                    scores.update(self.cache[cache_key])
                    self.trace.emit("retrieval", "Reused Jev judgment", concept=concept, ids=ids)
                    continue
            self.trace.emit("retrieval", "Jev relevance request", payload=payload)
            self.trace.before("Judge concept memories with Jev", category="retrieval", concept=concept)
            try:
                result = self.client.system_one(payload)
            except ProviderError as error:
                self.trace.emit("error", "Jev relevance request failed", error=str(error))
                raise
            self.trace.emit("retrieval", "Jev relevance response", concept=concept, result=result)
            model = result["model"]
            if model not in JEV_RESPONSE_MODELS and not re.fullmatch(r"jev-\d+\.\d+\.\d+", model):
                raise ValueError(f"Polza returned an unexpected Jev model: {model}")
            if set(result["answers"]) != set(ids):
                raise ValueError("Jev returned an unexpected model or evidence IDs")
            for key, answer in result["answers"].items():
                score = answer.get("noul")
                if answer["type"] != "noul" or type(score) not in (int, float) or not 0 <= score <= 1:
                    raise ValueError("Jev returned an invalid relevance probability")
                scores[key] = score
            if self.cache is not None:
                self.cache[cache_key] = {key: scores[key] for key in ids}
        return scores
