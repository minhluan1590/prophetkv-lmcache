"""The recompute-ratio sweep settings and the files each one is stored in.

One entry per (model, dataset, prompt layout) setting that has an n = 150
sweep.  Every derived artifact of a sweep is named here — the sweep result
files, the sweep table (``bench/sweep_table.py``), the power rows
(``bench/power.py``), the Holm adjustment (``bench/multiplicity.py``) and the
agreement counts (``bench/agreement.py --reference``) — so the docs, the
report tools and the tests read one list instead of repeating it.

Usage (from the repo root):

    python bench/sweep_settings.py            # list the settings and their files
"""

from __future__ import annotations

import pathlib
from dataclasses import dataclass

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "bench" / "results"

#: recompute ratios of a full sweep, in file order
PS = ("0.1", "0.2", "0.3", "0.5", "1.0")


@dataclass(frozen=True)
class Setting:
    key: str            # short id used in file names, e.g. "musique_1.5b_chat"
    label: str          # row label in the docs/FINDINGS.md tables
    model: str          # "0.5b" or "1.5b" (Qwen2.5-x-Instruct)
    dataset: str        # "musique" or "wikimqa"
    layout: str         # "raw" or "chat"
    sweep: str          # result-file pattern, ``{}`` is the ratio
    reference: str      # four-mode n = 150 result the sweep is paired with
    table: str          # bench/sweep_table.py output
    power: str          # bench/power.py output
    holm: str           # bench/multiplicity.py output (may hold several settings)
    agreement: str      # bench/agreement.py --reference output

    @property
    def model_name(self) -> str:
        return f"Qwen/Qwen2.5-{self.model.upper()}-Instruct"

    def sweep_files(self) -> list[str]:
        """The five result files, p = 0.1, 0.2, 0.3, 0.5 and 1.0."""
        return [self.sweep.format(p) for p in PS]


SETTINGS: tuple[Setting, ...] = (
    Setting("musique_1.5b", "Musique raw", "1.5b", "musique", "raw",
            "musique_1.5b_n150_sweep_p{}.json", "musique_1.5b_n150_p02_cudnn.json",
            "sweep_1.5b_table.json", "power_1.5b.json", "holm_sweeps_1.5b.json",
            "agreement_sweep_1.5b.json"),
    Setting("wikimqa_1.5b", "WikiMQA raw", "1.5b", "wikimqa", "raw",
            "wikimqa_1.5b_n150_sweep_p{}.json", "wikimqa_1.5b_n150_p02.json",
            "sweep_wikimqa_1.5b_table.json", "power_wikimqa_1.5b.json",
            "holm_sweeps_1.5b.json", "agreement_sweep_wikimqa_1.5b.json"),
    Setting("wikimqa_1.5b_chat", "WikiMQA chat", "1.5b", "wikimqa", "chat",
            "wikimqa_1.5b_n150_sweep_chat_p{}.json", "wikimqa_1.5b_n150_p02_chat.json",
            "sweep_wikimqa_1.5b_chat_table.json", "power_wikimqa_1.5b_chat.json",
            "holm_sweeps_1.5b.json", "agreement_sweep_wikimqa_1.5b_chat.json"),
    Setting("musique_0.5b", "Musique raw 0.5B", "0.5b", "musique", "raw",
            "musique_0.5b_n150_sweep_p{}.json", "musique_0.5b_n150_p02_cudnn.json",
            "sweep_0.5b_table.json", "power_0.5b.json", "holm_0.5b.json",
            "agreement_sweep_0.5b.json"),
    Setting("wikimqa_0.5b", "WikiMQA raw 0.5B", "0.5b", "wikimqa", "raw",
            "wikimqa_0.5b_n150_sweep_p{}.json", "wikimqa_0.5b_n150_p02.json",
            "sweep_wikimqa_0.5b_table.json", "power_wikimqa_0.5b.json",
            "holm_wikimqa_0.5b.json", "agreement_sweep_0.5b_wikimqa.json"),
    Setting("musique_1.5b_chat", "Musique chat", "1.5b", "musique", "chat",
            "musique_1.5b_n150_sweep_chat_p{}.json", "musique_1.5b_n150_p02_chat.json",
            "sweep_musique_1.5b_chat_table.json", "power_musique_1.5b_chat.json",
            "holm_musique_1.5b_chat.json", "agreement_sweep_musique_1.5b_chat.json"),
    Setting("musique_0.5b_chat", "Musique chat 0.5B", "0.5b", "musique", "chat",
            "musique_0.5b_n150_sweep_chat_p{}.json", "musique_0.5b_n150_p02_chat.json",
            "sweep_musique_0.5b_chat_table.json", "power_musique_0.5b_chat.json",
            "holm_musique_0.5b_chat.json", "agreement_sweep_musique_0.5b_chat.json"),
    Setting("wikimqa_0.5b_chat", "WikiMQA chat 0.5B", "0.5b", "wikimqa", "chat",
            "wikimqa_0.5b_n150_sweep_chat_p{}.json", "wikimqa_0.5b_n150_p02_chat.json",
            "sweep_wikimqa_0.5b_chat_table.json", "power_wikimqa_0.5b_chat.json",
            "holm_wikimqa_0.5b_chat.json", "agreement_sweep_wikimqa_0.5b_chat.json"),
    Setting("musique_3b", "Musique raw 3B", "3b", "musique", "raw",
            "musique_3b_n150_sweep_p{}.json", "musique_3b_n150_p02_cudnn.json",
            "sweep_musique_3b_table.json", "power_musique_3b.json",
            "holm_musique_3b.json", "agreement_sweep_musique_3b.json"),
)

BY_KEY = {s.key: s for s in SETTINGS}
BY_LABEL = {s.label: s for s in SETTINGS}


def files_of(setting: Setting) -> list[str]:
    """Every stored file of a setting (sweep files first, then the artifacts)."""
    return [*setting.sweep_files(), setting.reference, setting.table, setting.power,
            setting.holm, setting.agreement]


def missing(setting: Setting) -> list[str]:
    return [f for f in files_of(setting) if not (RESULTS / f).is_file()]


def main() -> int:
    for s in SETTINGS:
        gaps = missing(s)
        state = "complete" if not gaps else f"MISSING {', '.join(gaps)}"
        print(f"{s.key:<22} {s.label:<20} {s.model} {s.dataset} {s.layout:<5} {state}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
