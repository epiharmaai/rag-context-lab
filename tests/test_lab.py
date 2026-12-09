import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch
from io import BytesIO

from corpus import CASES, Doc, corpus
from lab import Cache, Lab, Line, STRATEGIES, make_chunks, pack
from model import generate
from run import evaluate, positions, score

ROOT = Path(__file__).resolve().parents[1]
JOURNEY = CASES[10]


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.lab = Lab(corpus())

    def test_graph_multihop_and_citations(self):
        r = self.lab.run(JOURNEY.question, "graph")
        self.assertEqual(r["answer"], JOURNEY.answer)
        self.assertEqual(tuple(r["citations"]), JOURNEY.gold)
        self.assertEqual(len(r["trace"][0]["visited"]), 3)

    def test_agentic_round_limit_and_observation_conditioning(self):
        limited = self.lab.run(JOURNEY.question, "adaptive", max_rounds=1)
        full = self.lab.run(JOURNEY.question, "adaptive")
        self.assertIsNone(limited["answer"])
        self.assertEqual(full["answer"], JOURNEY.answer)
        self.assertEqual([x["query"] for x in full["trace"]],
                         ["mint uses dependency", "kestrel operated by", "topaz escalation channel"])

    def test_graph_node_limit(self):
        self.assertIsNone(self.lab.run(JOURNEY.question, "graph", max_nodes=2)["answer"])

    def test_missing_and_conflicting_evidence(self):
        conflict = self.lab.run(CASES[-2].question, "graph")
        self.assertEqual(conflict["status"], "conflict")
        self.assertIsNone(conflict["answer"])
        self.assertEqual(set(conflict["citations"]), set(CASES[-2].gold))
        self.assertEqual(self.lab.run(CASES[-1].question, "graph")["status"], "insufficient-evidence")

    def test_chunker_preserves_stable_provenance(self):
        doc = Doc("one", "test", ("First example.", "Second example.", "Third example."))
        spans = make_chunks((doc,), "sliding")
        self.assertEqual(spans[0].lines[-1], spans[1].lines[0])
        self.assertEqual([x.id for x in pack(tuple(s.lines for s in spans), 50, "example")],
                         ["one:1","one:2","one:3"])

    def test_compaction_fits_when_whole_chunk_does_not(self):
        lines = (Line("x:1","test","Atlas retry window is 14 minutes."),
                 Line("x:2","test","Irrelevant introduction about migration and review queues."))
        self.assertEqual(pack((lines,), lines[0].units, "retry window", "whole"), ())
        self.assertEqual(pack((lines,), lines[0].units, "retry window"), (lines[0],))

    def test_all_bounded_strategies_respect_budget(self):
        for strategy in STRATEGIES:
            if strategy != "long":
                with self.subTest(strategy=strategy):
                    r = self.lab.run(JOURNEY.question, strategy, budget=13, chunker="doc")
                    self.assertLessEqual(r["context_units"], 13)

    def test_scope_and_revision_isolate_warm_retrieval_cache(self):
        q = CASES[-3].question
        for strategy in STRATEGIES:
            with self.subTest(strategy=strategy):
                self.lab.run(q, strategy, tenant="ops")
                r = self.lab.run(q, strategy)
                self.assertNotIn("KEY-PRIVATE", json.dumps(r))
        self.assertEqual(self.lab.run(q, "graph", tenant="ops")["answer"], "KEY-PRIVATE-921")
        self.assertIsNone(self.lab.run(q, "graph", tenant="ops", scope="ops")["answer"])
        q = CASES[0].question
        self.assertFalse(self.lab.run(q)["trace"][0]["cached"])
        self.assertTrue(self.lab.run(q)["trace"][0]["cached"])
        changed = Lab(tuple(d for d in corpus() if d.id != "atlas"), cache=self.lab.cache)
        self.assertFalse(changed.run(q)["trace"][0]["cached"])

    def test_archived_and_draft_never_in_context(self):
        ids = {x["id"].partition(":")[0] for x in self.lab.run(CASES[0].question,"long")["context"]}
        self.assertFalse({"atlas-old","quill-draft","mint-private"} & ids)

    def test_memory_explicit_isolated_expiring_and_erasable(self):
        now = [0]
        self.lab.memory.cache = Cache(ttl=1, clock=lambda: now[0])
        mem = self.lab.memory
        q = "What is the release code for it?"
        mem.confirm("public", "alice", "Atlas")
        self.assertEqual(self.lab.run(q,"graph",session="alice")["answer"], "AX-17")
        self.assertIsNone(self.lab.run(q,"graph",session="bob")["answer"])
        self.assertIsNone(self.lab.run(q,"graph",tenant="ops",session="alice")["answer"])
        mem.forget("public","alice")
        self.assertEqual(mem.rewrite("public","alice",q), q)
        mem.confirm("public","alice","Nova")
        now[0] = 2
        self.assertEqual(mem.rewrite("public","alice",q), q)

    def test_cache_lru_and_ttl(self):
        time = [0]
        cache = Cache(capacity=2, ttl=5, clock=lambda:time[0])
        cache.put("x", 1)
        cache.put("y", 2)
        self.assertEqual(cache.get("x"), 1)
        cache.put("z", 3)
        self.assertIsNone(cache.get("y"))
        time[0] = 5
        self.assertIsNone(cache.get("x"))

    def test_positions_control_content_and_keep_question(self):
        contexts = []
        def reader(item, model, **kwargs):
            contexts.append([x["id"] for x in item["context"]])
            return {"answer":JOURNEY.answer, "citations":list(JOURNEY.gold), "status":"model"}
        with patch("run.generate", side_effect=reader):
            results = positions(self.lab,JOURNEY,"fixture-model",11434,8192)
        self.assertEqual(len(results["results"]),3)
        self.assertEqual(set(contexts[0]),set(contexts[1]))
        self.assertEqual(set(contexts[1]),set(contexts[2]))
        self.assertEqual(tuple(contexts[0][:3]),JOURNEY.gold)
        self.assertEqual(tuple(contexts[2][-3:]),JOURNEY.gold)
        self.assertNotIn(contexts[1].index(JOURNEY.gold[0]), (0, len(contexts[1])-3))

    def test_model_adapter_rejects_bad_citations(self):
        item = self.lab.run(JOURNEY.question,"graph")
        def payload(refs):
            return BytesIO(json.dumps({"message":{"content":json.dumps({"answer":"from model","citations":refs})},
                                       "prompt_eval_count":27}).encode())
        with patch("model.build_opener") as client:
            client.return_value.open.return_value = payload(item["citations"])
            self.assertEqual(generate(item,"local")["status"],"model")
            request = client.return_value.open.call_args.args[0]
            self.assertEqual(request.full_url,"http://127.0.0.1:11434/api/chat")
            self.assertFalse(json.loads(request.data)["stream"])
            client.return_value.open.return_value = payload(["private:1"])
            self.assertEqual(generate(item,"local")["status"],"invalid-model-output")

    def test_cli_and_evaluation_slice(self):
        out = subprocess.check_output([sys.executable,"run.py","ask",JOURNEY.question,
                                      "--strategy","graph"], cwd=ROOT, text=True)
        self.assertTrue(score(JOURNEY,json.loads(out))["grounded_exact"])
        report = evaluate()["summary"]
        self.assertEqual(report["graph"]["distributed"]["grounded"], 6)
        self.assertEqual(report["rerank"]["distributed"]["grounded"], 0)


if __name__ == "__main__":
    unittest.main()
