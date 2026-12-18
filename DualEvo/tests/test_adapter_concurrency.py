"""Exercise the code emitted for the eight-port GPT adapter without a model."""
import os
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch


BUILDER = Path(__file__).resolve().parents[1] / "deploy/model_retry_v1/build_adapter.py"
patch_gpt = runpy.run_path(str(BUILDER))["patch_gpt_executor"]
RUNNER = """
import os
workers = 32 if qualified_tests else 8 if gpt_executor else 16 if ccc_workers else 8 * per_gpu
def make_provider(port, relay_port=1234):
            provider = dict(baseURL=f'http://127.0.0.1:{relay_port}/{port}/v1')
            if gpt_executor:
                provider.update(api='openai-responses',displayName=execution_model,apiKeyEnv='SAB_GPT_SESSION_KEY')
            return provider
"""


def load_runner(gpt=True, **overrides):
    settings = dict(gpt_executor=gpt, qualified_tests=False, ccc_workers=False,
                    per_gpu=1, execution_model="gpt-6.2-sol")
    settings.update(overrides)
    exec(patch_gpt(RUNNER), settings)
    return settings


class AdapterConcurrencyTest(unittest.TestCase):
    def test_gpt_slots_and_private_sessions(self):
        with patch.dict(os.environ):
            os.environ.pop("SAB_GPT_WORKERS", None)
            runner = load_runner()
            self.assertEqual(runner["workers"], 16)
            urls = [runner["make_provider"](8000 + i % 8)["baseURL"] for i in range(16)]
            self.assertEqual(len({url.split("/")[-2] for url in urls}), 16)
            for url in urls:
                self.assertRegex(url, r"^http://127\.0\.0\.1:1234/800[0-7]/[0-9a-f]{32}/v1$")
            for value in (1, 8, 16):
                os.environ["SAB_GPT_WORKERS"] = str(value)
                self.assertEqual(load_runner()["workers"], value)
            for value in ("0", "-1", "17", "bad"):
                os.environ["SAB_GPT_WORKERS"] = value
                with self.assertRaises(ValueError):
                    load_runner()

    def test_other_modes_keep_their_schedule(self):
        with patch.dict(os.environ, SAB_GPT_WORKERS="invalid"):
            self.assertEqual(load_runner(False)["workers"], 8)
            self.assertEqual(load_runner(False, per_gpu=2)["workers"], 16)
            self.assertEqual(load_runner(False, ccc_workers=True)["workers"], 16)
            self.assertEqual(load_runner(False, qualified_tests=True)["workers"], 32)
            self.assertEqual(load_runner(False)["make_provider"](29000)["baseURL"],
                             "http://127.0.0.1:1234/29000/v1")
            self.assertEqual(patch_gpt("workers=10"), "workers=10")
