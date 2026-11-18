**English** | [简体中文](README.md)

<img src="assets/logo.svg" alt="pathlm" width="200">

# PathLM Research Wiki

Systematically explore language model architecture variants: from layer skipping, repeated layers and skip readouts to shifting information rightward and alternative generation methods, understand what these ideas could enable, what they cost, and when they fail.

The research starts from the user's architecture ideas and existing experiments, using **a research tree and a guide to individual experiments** to organise questions, evidence and reproduction methods. There are currently 46 research items arranged by axis; the catalog helps inspect coverage and omissions, and entries may remain empty. Index completeness, format compliance and credible conclusions require separate checks; the existing catalog does not establish that the design space is exhausted.

The current priorities are to audit whether old results answer the original questions, map what has been studied, what remains unstudied and what merits further work, and verify prior research to find substantive gaps beyond its mechanisms and strong baselines. Old verdicts are research assets awaiting review: they deserve neither blanket endorsement nor blanket rejection merely because they have been challenged. Each item should explain the intended capability, observed consequences and limits of its evidence.

Research is limited to individual experiments, without combination experiments. Training and evaluation can provide research evidence; the main deliverables are verifiable findings and a research guide. The user has explicitly authorised GPU work to resume. Windows and CPU load limits remain in effect; GPU environment preparation and bounded experiments follow the isolation, mutual exclusion and acceptance requirements in the [current plan](docs/plan.md). This authorisation does not establish environment readiness or restart every historical work item.

## Windows: start with lightweight auditing

Open PowerShell at the repository root. The existing local project interpreter is `D:/vibe/pathlm/.scratch/2026-11-12-runtime/venv310/Scripts/python.exe`; the foundation review verified its Python, PyYAML and pytest. The default `python` may select another version, which does not establish that project dependencies are missing. No new environment or large dependency installation is needed for the current audit.

```powershell
$env:PYTHONUTF8='1'
& .scratch/2026-11-12-runtime/venv310/Scripts/python.exe -X utf8 tools/summary.py --check
```

This entry point reads fields and evidence without running a model. Passing validation does not establish scientific acceptance. See the [foundation report](.scratch/2026-11-13-deep-audit/foundation/REPORT.md) and its independent review for other lightweight checks and their verified scope. This local interpreter is not committed or guaranteed in a clean clone; `tools/bootstrap.sh` describes environment preparation elsewhere, with the previous audit stage limited to a minimal CPU environment. Isolated dependencies for resumed GPU work follow the current plan.

## What it can do today

Start with the [current architecture research map](atlas/research-map.md), which connects the core ideas to individual questions, evidence boundaries and remaining differences. Its header records integration and final-review status; this entry point does not treat a draft as whole-tree acceptance.

- **Research catalog**: `docs/catalog.md` holds one line per research item (id / title / purpose / acceptance / expected output / status / pointer), generated verbatim from 46 `project.yaml` files — hand edits turn the check red.
- **Six research axes plus three side lines**: time · depth · width · experts (MoE) · quantization · prediction, plus references, engineering discipline and backlog (axes 7 and 8 are never greenlit as research items — they keep ledgers and side experiments only).
- **Historical law identifiers and bounded observations**: `atlas/playbook.md` holds the statements and their applicability boundaries; `atlas/cost-table.md` (generated) lines each law up with its evidence and its observed cost.
- **Reproducibility inventory**: `atlas/repro.md` (generated) answers per experiment where the run is, whether its artifacts are in the repo, how to re-run it, whether it is byte-reproducible, and what is missing.
- **Findings index**: `atlas/FINDINGS.md`, one conclusion per line, pointing at homes rather than holding numbers.
- **Research priorities**: `atlas/triage.md` ranks research items by "can this change a decision" with historical batches retained for tracing and current priorities based on substantive differences.
- **Engine and eval kit**: variable-depth incremental decoding (`pathlm/depth_ar.py`), the eval suite (`eval.py` / `gen_quality.py`), the allocator (`slider.py`) and model parts (`model.py`, `exit_policy.py`, …), with arm configs in `configs/` and entry points in `train_*.py` / `probe_*.py`.
- **Machine checks**: every `--check` under `tools/` is a gate that can fail, and `tests/` pins the discipline down as unit tests.

## How the repository is organised

The repo is cut into **three layers**; a fact has exactly one home, and other layers only carry pointers:

| Layer | Directories | What it owns |
|---|---|---|
| **meta** | repo root + `docs/` | what this repo is, the research catalog, the layer contract and assignment template, milestones and work packages, the migration ledger |
| **research** | `axes/**`, `atlas/**` | each item's facts (`project.yaml` is its source of truth), cross-cell summaries (laws, cost table, reproducibility list, ranking, paper plan) |
| **engineering** | `harness/**`, `tools/**`, `tests/**` | format contracts and measurement discipline, engine capability surface, generators and checks, shared base |

```
README.md / README.en.md   front page (Chinese primary, English mirror)
AGENTS.md                  layer contract, assignment template, collaboration rules (written for agents)
CONTRIBUTING.md            contribution flow and hard rules
docs/                      meta: catalog.md (generated) / plan.md / structure.md / ledger.md
atlas/                     research cross-cell summaries: playbook / cost-table / repro / triage / FINDINGS / design / paper-plan
axes/                      research per item: <axis>/<item>/project.yaml (source of truth)
harness/                   engineering: SCHEMA / research-schema / methodology / engine_capability
tools/                     engineering: generators and --check gates (incl. bootstrap.sh, evalkit/)
tests/                     engineering: shared-base tests
pathlm/ configs/ train_*.py probe_*.py slider.py
                           shared base and historical engine (kept in place; migration plan in atlas/design.md)
.scratch/                  historical tickets and raw evidence (read-only log, not authoritative)
archive/                   legacy project, read-only
assets/                    logo
LICENSE.md                 full AGPL-3.0 text
```

The layers talk in exactly three ways: **pointers** (everything else links to the fact's home), **generated artifacts** (catalog / cost table / reproducibility list are produced verbatim from their sources by `tools/`, and `--check` compares them byte for byte against any hand edit), and **machine checks** (`tools/check_meta_layer.py` fails when a research reading shows up in a meta document, `tools/check_docs.py` fails on unresolvable references or an incomplete per-layer index). Ownership is therefore not a convention — it can turn red.

The life of a research item: the meta layer hands out a contract following the template in `AGENTS.md` (goal / scope / authoritative inputs / deliverables and acceptance / budget / stop condition) → the research layer pre-registers criteria under `axes/<axis>/<item>/`, runs experiments, lands readings and verdicts → cross-cell facts are summarised in `atlas/` → a reviewer with a fresh context inspects it until nothing is left to find.

## Developing and self-checking

The following are optional development entry points, not this audit’s execution list. Current work is limited to permitted static and lightweight checks; these examples do not authorise model dependencies, training, inference or full tests. Use the verified project interpreter above for lightweight Windows commands.

```bash
pip install -r requirements-dev.txt        # optional full model-development stack; not run in this audit
```

Run the checks for the layer you touched (each is an exit-code gate):

```bash
# meta layer
python3 tools/build_catalog.py --check     # catalog and project.yaml agree byte for byte
python3 tools/check_meta_layer.py --check  # no research readings inside meta documents
python3 tools/check_ledger.py --check      # migration ledger complete, homes exist, deletions justified
python3 tools/check_docs.py --check        # references resolve and all three layer indexes are complete

# research layer
python3 tools/summary.py --check           # item fields / evidence / basis (= tools/check_tree.py)
python3 tools/build_cost_table.py --check  # atlas/cost-table.md matches project.yaml byte for byte
python3 tools/inventory_runs.py --check    # atlas/repro.md matches what is on disk
python3 -m pytest tests/ -q                # full shared-base tests, outside this lightweight audit
```

Change facts only at their source, then re-run the generator: the catalog and the cost table come from `project.yaml`, the reproducibility list comes from the runs on disk. **Generated files are never hand-edited** — `--check` turns red.

## What a clean clone cannot rebuild

- **Data**: raw data is not committed, bundled with a clean clone or automatically downloaded. This workspace has restored the raw corpus; see the [data restoration record](.scratch/2026-11-13-deep-audit/data-restoration/REPORT.md) for provenance and validation. This does not establish that training caches or old run inputs have been restored.
- **Per-run raw artifacts**: `runs/` under each experiment directory is git-ignored; the `analysis.md` / `results.json` that are committed are in the repo. Which experiments are byte-reproducible and what is missing is answered per experiment in `atlas/repro.md`.
- **Weights**: derived weights are not committed. Restoring the raw corpus cannot restore old weights, and downloading other weights is not retraining or reproducing an old run. Model execution requires the current resource and experiment authorisation.
- **Models and devices**: lightweight documentation checks do not need the model stack. Model and device checks require their own dependency and capability validation. This audit runs neither models nor full tests; historical device records do not guarantee the current environment.

## Contributing

- **Report a problem**: open an issue or a PR here. One sentence saying which file, which conclusion, and where you think it is wrong beats a long essay.
- **Before a PR**: run the checks for your layer (the two blocks above) and write numbers the way `harness/methodology.md` asks.
- **Contribution rules**: start at `CONTRIBUTING.md`; format contracts are in `harness/SCHEMA.md` and `harness/research-schema.md`, tree layout in `docs/structure.md`.
- New experiments must bind a contract before training (`python3 tools/prereg_bind.py <experiment dir>`), and the binding is committed.

## Future directions

Use the [research map](atlas/research-map.md) and [current priorities](atlas/triage.md) to identify what prior work already answers and which specific differences could change a decision. Items without an independent contribution may remain pending; filling the catalog is not a reason to repeat experiments.

Research sources, historical observations and reproducibility records are existing assets with acceptance boundaries stated in their audits and reviews. Packaging changes and paper claims remain candidate plans, rather than architecture-capability acceptance; see `atlas/paper-plan.md`. Model resumption and resource decisions follow the current boundaries in `docs/plan.md`, without creating a queue or promising automatic continuation here.

## License

**Code license: AGPL-3.0**, full text in `LICENSE.md` (copyright ZisIsNotZis).

**Documentation and paper licensing is decided separately**: `LICENSE.md` covers code; `atlas/paper-plan.md` aims at public citability, and documentation usually takes a CC BY-style license — not yet settled.
