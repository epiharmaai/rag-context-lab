import json
from pathlib import Path
import subprocess
import sys
import unittest

from corpus import CASES, corpus
from evalops import aggregate, assess, evaluate, gate, measure, trajectory
from judge_eval import calibrate, metrics
from lab import Lab

ROOT = Path(__file__).resolve().parents[1]


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lab = Lab(corpus())
        cls.baseline = evaluate()

    def test_quality_gate_and_real_regressions(self):
        self.assertEqual(gate(self.baseline), [])
        narrow = evaluate("narrow")
        self.assertTrue(gate(narrow))
        self.assertEqual(narrow["systems"]["adaptive"]["errors"], {"missed_conflict":1})
        rounds = evaluate("one-round")
        self.assertEqual(rounds["systems"]["adaptive"]["distributed"],0)
        self.assertTrue(gate(rounds))
        cli=subprocess.run([sys.executable,"evalops.py","evaluate","--gate","--mutation","narrow"],
                           cwd=ROOT, capture_output=True, check=False)
        self.assertEqual(cli.returncode,1)
        self.assertIn(b"guardrails",cli.stdout)

    def test_same_context_isolates_reader_error(self):
        c=CASES[0]
        r=self.lab.run(c.question,"graph")
        full=self.lab.run(c.question,"long")["context"]
        wrong=assess(c,r | {"answer":"XX-0"},full)
        self.assertEqual(wrong["failure"],"reader_error")
        self.assertTrue(wrong["oracle_grounded"])
        self.assertEqual(wrong["context_recall"],1)

    def test_same_candidate_pool_isolates_packing_loss(self):
        c=CASES[0]
        r=self.lab.run(c.question,"adaptive",budget=1)
        full=self.lab.run(c.question,"long")["context"]
        row=assess(c,r,full)
        self.assertEqual(row["candidate_recall"],1)
        self.assertEqual(row["context_recall"],0)
        self.assertEqual(row["failure"],"packing_loss")

    def test_trajectory_does_not_pass_wrong_or_duplicate_hop(self):
        c=CASES[10]
        r=self.lab.run(c.question,"adaptive")
        full={l["id"]:l["text"] for l in self.lab.run(c.question,"long")["context"]}
        self.assertFalse(trajectory(c.question,r["trace"],full)["errors"])
        broken=list(r["trace"])
        broken[1]=broken[0]
        t=trajectory(c.question,broken,full)
        self.assertEqual(t["duplicate"],1)
        self.assertIn("wrong-hop",t["errors"])

    def test_measure_hides_text_and_never_treats_unknown_tokens_as_zero(self):
        event=measure(self.lab,CASES[0],"adaptive")
        self.assertIsNone(event["input_tokens"])
        self.assertIsNone(event["cost_usd_estimate"])
        self.assertNotIn(CASES[0].question,json.dumps(event))
        self.assertNotIn("AX-17",json.dumps(event))
        self.assertGreater(event["wall_ms"],0)
        row=aggregate([event])[0]
        self.assertEqual(row["usage"]["input_tokens"],{"sum":None,"observed":0,"total":1})
        self.assertTrue(row["low_sample"])

    def test_model_usage_rates_and_alerts_are_separate_from_offline(self):
        def generator(_result,_model):
            return {"status":"model","answer":"AX-17","prompt_tokens":250,"completion_tokens":12}
        event=measure(self.lab,CASES[0],"adaptive",ollama="fixture",rates=(2,4),generator=generator)
        self.assertAlmostEqual(event["cost_usd_estimate"],.000548)
        data=[event | {"wall_ms":400}] * 12
        data+= [measure(self.lab,CASES[0],"adaptive")]
        model=next(r for r in aggregate(data,input_p95_cap=200,mean_cost_cap=.0004) if r["backend"]=="fixture")
        self.assertEqual(set(model["alerts"]),{"p95_latency","input_tokens_p95","mean_cost"})
        self.assertEqual(model["usage"]["input_tokens"]["sum"],3000)
        self.assertIn("model_ms",model["stage_p95_ms"])
        self.assertEqual(aggregate(data,since=event["ts_unix"]+100),[])

    def test_judge_holdout_does_not_choose_threshold_and_review_has_coverage(self):
        rows=[{"id":str(i),"source_id":str(i),"split":s,"label":t,"generator":"test","implicit_true":False}
              for i,(s,t) in enumerate([("train",False),("train",True),("test",False),("test",True)])]
        both=calibrate(rows,{"0":.1,"1":.45,"2":.42,"3":.99})
        self.assertEqual(both["selected_threshold"],.4)
        other=calibrate(rows,{"0":.1,"1":.45,"2":.99,"3":.42})
        self.assertEqual(other["selected_threshold"],both["selected_threshold"])
        self.assertEqual(metrics(rows[2:],{"2":.42},.4,.1)["coverage"],0)
        self.assertEqual(metrics(rows[2:],{"2":.42},.4,.1)["invalid"],1)


if __name__=="__main__":
    unittest.main()
