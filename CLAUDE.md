# Notes for anyone (human or agent) changing this repo

- `docs/ARCHITECTURE.md` is the plain-language map of the whole system. Every change to a stage (a new input,
  rule, threshold, evening step or output file) updates the matching section there in the same pull request,
  including its "weaknesses and bottlenecks" notes and the "Last updated" line.
- Everything must stay free: no paid data or APIs.
- Evening steps (`backend/src/evening.py`) must never be able to break the 6 PM collection: wrap new steps with `_step`.
- Tests: `cd backend && python -m pytest -q` (synthetic data only, no network).
- Interface changes (`dashboard/`) follow `docs/DESIGN_STANDARDS.md` (no AI-slop patterns; check dark and light).
  The System > Pipeline map is drawn from `dashboard/pipeline.js`: a new component or step goes there too.
