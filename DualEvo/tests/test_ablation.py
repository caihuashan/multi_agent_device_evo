import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from dual_evo.ablation import BASE_ARMS, ROUTES, memory_options, retrieval_options, select_arm, source_paths
from dual_evo.cli import build_parser
from dual_evo.dsh_backend import evolve
from dual_evo.expert_prior import GENERAL_C5_PATH
from dual_evo.stream_memory import StreamMemory


class AblationTest(TestCase):
    def test_presets_override_ambient_settings(self):
        env = dict(DSH_WEB_SEARCH_MODE='dual', DSH_INTERNAL_MEMORY_MODE='cross_domain',
                   DSH_CROSS_DOMAIN_INDEXES='["old"]', DSH_PARETO_FEEDBACK='off',
                   DSH_EVOLUTION_WIKI='off', DSH_GENERAL_C5='on')
        model = SimpleNamespace(model='fixture', base_url='http://localhost.invalid', api_key='')
        with TemporaryDirectory() as root, patch.dict(os.environ, env):
            for arm in BASE_ARMS:
                cli = build_parser().parse_args(['evolve-dsh', '--dsh-tasks', 'dummy', '--output-dir', root,
                                                 '--ablation', arm.replace('+', ' + ')])
                self.assertEqual(cli.ablation, arm)
                memory = StreamMemory(Path(root)/arm, model, **memory_options(arm))
                self.assertTrue(memory.pareto_feedback)
                self.assertEqual(memory.effective_internal_memory_mode, 'in_domain_full')
                self.assertEqual(memory.env['DSH_CROSS_DOMAIN_INDEXES'], '[]')
                self.assertEqual(memory.effective_web_search_mode, 'none')
                self.assertEqual(memory.wiki_enabled, arm != 'C3')
                self.assertEqual(bool(memory.expert_prior), arm == 'C3+C4+C5')
                if memory.expert_prior:
                    self.assertEqual(memory.expert_prior['text'], GENERAL_C5_PATH.read_text())

    def test_retrieval_arms(self):
        for name, expected in ROUTES.items():
            args = build_parser().parse_args(["evolve-dsh", "--dsh-tasks", "dummy", "--output-dir", "output",
                                              "--ablation", name])
            settings = memory_options(args.ablation)
            self.assertEqual(settings["retrieval_routes"], expected)
            self.assertTrue(settings["evolution_wiki"])
            self.assertEqual(bool(settings["expert_prior_path"]), name.endswith("+C5"))
            self.assertEqual(settings["web_search_mode"], "none")
        with self.assertRaises(ValueError):
            source_paths("C3+C4+R", [])
        with self.assertRaises(ValueError):
            source_paths("C3", [__file__])
        self.assertEqual(source_paths("C3+C4+R1", [__file__]), [str(Path(__file__).resolve())])

    def test_separate_retrieval_flags(self):
        cli = build_parser().parse_args(["evolve-dsh", "--dsh-tasks", "dummy", "--output-dir", "output",
                                         "--ablation", "C3+C4+R", "--r1-kinds", "K2,K3",
                                         "--retrieval-search-url", "https://search.invalid/",
                                         "--retrieval-search-key-env", "SEARCH_ONLY"])
        opts = retrieval_options(cli, cli.ablation)
        self.assertEqual(opts["r1_kinds"], "K2,K3")
        self.assertEqual(opts["retrieval_search"], {"url":"https://search.invalid/", "key_env":"SEARCH_ONLY"})
        with self.assertRaises(ValueError):
            retrieval_options(cli, "C3+C4+R1")
        with self.assertRaises(ValueError):
            retrieval_options(cli, "C3+C4+R2")

    def test_resume_and_conflicts(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(select_arm(saved='C3+C4'), 'C3+C4')
            self.assertIsNone(select_arm())
            self.assertEqual(memory_options(None, evolution_wiki=False), dict(evolution_wiki=False))
            with self.assertRaises(ValueError):
                select_arm('C3', saved='C3+C4')
            with self.assertRaises(ValueError):
                select_arm('C3+C5')
            with self.assertRaises(ValueError):
                evolve(SimpleNamespace(ablation='C3', evolution_wiki=True))
            with self.assertRaises(ValueError):
                evolve(SimpleNamespace(ablation='C3+C4', proposer_expert_prior=GENERAL_C5_PATH))
            with self.assertRaises(ValueError):
                evolve(SimpleNamespace(ablation='C3+C4+C5', executor_retrieval_mode='dual'))
        with patch.dict(os.environ, {'DSH_ABLATION': 'c3+c4'}):
            self.assertEqual(select_arm(), 'C3+C4')
