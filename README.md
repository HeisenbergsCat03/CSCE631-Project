# Can an LLM Be a Mediator? (CSCE 631 course project, Fall 2026)

Final report: `report/final_report.pdf`. Slides: `slides/slides.pdf`. Pre-registration and deviation log: `PREREG.md`.

## Layout
- `src/games.py, design.py, nash.py, baselines.py`: games, CE linear programs, IC checker, exact deviation gains, payoff edits, Nash equilibria, regret-matching baseline
- `src/prompts.py`: all prompts and parsers
- `src/run.py`: Part A (mediator) and Part B (players)
- `src/extensions.py`, `extensions2.py`, `extensions3.py`: E1-E3, E4-E6, E7-E9
- `src/analyze.py`: main tables; `src/slide_figs.py`: figures; `src/test_core.py`: unit tests (pytest)
- `data/design*.json`: frozen designs (hashes in PREREG.md); `data/*.jsonl`: every model reply; `data/summary*.json`: all reported numbers

## Setup
    pip install -r requirements.txt
Credentials (TAMU AI gateway) go in a `.env` file in this directory: `TAMU_API_KEY=...` and `TAMU_CF_COOKIE=CF_Authorization=...`. They are not distributed.

## Reproduce
From `src/`, the commands in Appendix B of the report. Analysis only (no API access needed):
    python analyze.py; python extensions.py analyze; python extensions2.py analyze; python extensions3.py analyze; python slide_figs.py
Model calls are stochastic and go to hosted models whose versions may change; reruns of the analysis on the saved replies are exact.
