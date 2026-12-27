import json
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from test_method import TRACE, Encoder, Stub, grades

from r2mem import __main__ as cli
from r2mem.common import read


class Pipeline(unittest.TestCase):
    def test_resume(self):
        class Documents:
            def __init__(self, *args):
                self.model = model

            def run(self, rows, ids, out, seed=None, bank=None):
                for q in ids:
                    if seed is not None:
                        for entries in bank.records.values():
                            self_ids = {e["qid"] for e in entries}
                            if self_ids.intersection(ids):
                                raise AssertionError("Source/test overlap")
                    cli.write(
                        out / f"{q}.json",
                        {
                            "qid": q,
                            "seed": seed,
                            "pred": "x",
                            "trace": TRACE,
                            "checkpoint": "same",
                            "f1": 10 if seed is None else 15,
                        },
                    )

        model = Stub(
            *[{"thinking": "ok", "summary": "notes", "situation": "a", "experience": "rule"}] * 24
        )
        judge = Stub(*[{"results": grades()}] * 3)
        rows = {
            f"q{n}": {"question": "question", "gold": ["reference"], "sid": "document"}
            for n in range(5)
        }
        parts = {"source": ["q0", "q1", "q2"], "test": ["q3", "q4"]}
        with (
            TemporaryDirectory() as tmp,
            patch.object(cli, "Documents", Documents),
            patch.object(cli.data, "load", return_value=(rows, {})),
            patch.object(cli.data, "split", return_value=parts),
            patch.object(cli, "endpoint", return_value=judge),
            patch.dict(
                sys.modules,
                {
                    "sentence_transformers": SimpleNamespace(
                        SentenceTransformer=lambda *a, **kw: Encoder()
                    )
                },
            ),
            patch.object(
                sys,
                "argv",
                ["r2mem", "hotpotqa", "--seeds", "42", "--output", tmp, "--workers", "1"],
            ),
            redirect_stdout(StringIO()),
        ):
            cli.main()
            cli.main()
            self.assertEqual(len(judge.requests), 3)
            self.assertEqual(len(model.requests), 24)
            out = Path(tmp) / "hotpotqa-56k/Qwen2.5-7B-Instruct"
            self.assertEqual(
                read(out / "report-42.json")["summary"]["overall"]["f1"],
                {"gam": {"mean": 10}, "r2mem": {"mean": 15}},
            )
            path = out / "42/bank.json"
            path.write_text(json.dumps({}), encoding="utf-8")
            with self.assertRaises(ValueError):
                cli.main()
