import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

from .websearch_candidates import ROUTES, choose, replay
from .websearch_replay import FrozenMemory


class CandidateTests(unittest.TestCase):
    def test_isolation_comparison_and_resume(self):
        prompts, searches, rankings = [], [], []
        query = "What is the object's diameter?"

        def actor(prompt, system, response_schema):
            data = json.loads(prompt)
            prompts.append(data)
            route = data.get("route")
            if data["stage"] == "discover":
                result = {"query": route, "backup": "other", "clue": route + " clue"}
            elif data["stage"] == "inspect":
                result = {"document": next(iter(data["hits"])), "candidate": route}
            elif data["stage"] == "compare":
                result = {
                    "rows": [
                        {
                            "candidate": "independent",
                            "constraint": "size",
                            "status": "support",
                            "passage": "2:0",
                        }
                    ],
                    "choice": "select",
                    "candidate": "independent",
                    "passages": ["2:0"],
                    "document": "",
                    "query": "",
                    "backup": "",
                    "clue": "",
                }
            else:
                result = {"answer": "2 cm", "passage": "2:0"}
            self.assertEqual(set(result), set(response_schema["required"]))
            return json.dumps(result)

        def search(text):
            searches.append(text)
            return json.dumps(
                [{"docid": str(len(searches)), "snippet": text + " snippet"}]
            )

        def judge(clue, name, spans):
            if len(rankings) == 1 and not interrupted[0]:
                interrupted[0] = True
                raise TimeoutError
            rankings.append((clue, name))
            return dict.fromkeys(spans, 0.8)

        interrupted = [False]

        def get_doc(doc):
            return json.dumps({"docid": doc, "text": f"Diameter {doc} cm."})

        with TemporaryDirectory() as folder:
            args = (
                SimpleNamespace(search=search, get_document=get_doc),
                SimpleNamespace(run=actor),
                FrozenMemory(query, "[confirmed] sentinel"),
                Mock(),
                Path(folder),
                query,
                Mock(),
                judge,
            )
            with self.assertRaises(TimeoutError):
                replay(*args)
            self.assertEqual(len(prompts), 6)
            result = replay(*args)
            self.assertEqual(replay(*args), result)
        self.assertEqual(searches, list(ROUTES))
        self.assertIn("sentinel", prompts[0]["PCMS"])
        for data in prompts[2:6]:
            self.assertEqual(data["PCMS"], "")
            self.assertNotIn("memory snippet", json.dumps(data))
        self.assertEqual(len(set(rankings)), 12)
        self.assertEqual(len(rankings), 12)
        self.assertEqual(set(prompts[6]["concepts"]), set(ROUTES))
        self.assertEqual(prompts[7]["selected"], "independent")
        self.assertEqual(len(prompts), 8)
        self.assertEqual(result["answer"], "2 cm")
        self.assertEqual(result["citations"][0]["docid"], "2")

    def test_duplicate_search_uses_backup(self):
        move = choose(
            {"queries": ["same"]},
            {"stage": "discover", "route": "independent"},
            {"query": "same", "backup": "distinct", "clue": "size"},
            {},
        )
        self.assertTrue(move["redirected"])
        self.assertEqual(move["argument"], "distinct")
