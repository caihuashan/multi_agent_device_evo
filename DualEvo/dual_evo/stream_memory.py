"""DualEvo adapter for the C3/C4 implementation in dsh_complex."""
from pathlib import Path

from dual_evo.dsh_bridge import default_dsh_complex_repo, load_memory, require_dsh_complex
from dual_evo.expert_prior import freeze_prior


class StreamMemory:
    def __init__(self, output, proposer, *, dsh_repo=None, expert_prior_path=None, **settings):
        from dual_evo.stream_planning import _ask

        backend = load_memory(dsh_repo)
        analyzer = backend.Analyzer(proposer.model, lambda system, data, tokens: _ask(proposer, system, data, tokens))
        self.store = backend.ExperienceMemory(output, proposer, analyzer=analyzer, **settings)
        self.expert_prior = freeze_prior(expert_prior_path, self.store.home)

    def __getattr__(self, name):
        return getattr(self.store, name)

    @property
    def reader(self):
        return self.store.reader

    @reader.setter
    def reader(self, path):
        self.store.reader = Path(path)

    @property
    def files(self):
        return self.store.files

    @files.setter
    def files(self, values):
        self.store.files = list(values)

    def plan(self, archive, proposer, parent, domain, limit, *, native_home=None):
        from dual_evo.stream_planning import select_directions

        if self.expert_prior and self.expert_prior["domain"] not in (domain, "*"):
            raise ValueError(f"C5 expert prior does not cover domain {domain}")
        prepared = self.store.prepare(
            archive, parent, domain, limit, native_home=native_home,
            native=getattr(parent.draft, "editable", None) is not None,
        )
        directions, planning = select_directions(
            proposer, prepared.report, parent, domain, limit,
            expert_prior=self.expert_prior, windows=prepared.windows,
        )
        report = self.store.materialize(prepared, planning)
        if self.expert_prior:
            digest = self.expert_prior["sha256"]
            report["expert_prior_sha256"] = digest
            for packet in report["directions"].values():
                packet["expert_prior_sha256"] = digest
        self.store.commit(prepared, parent)
        return directions, report
