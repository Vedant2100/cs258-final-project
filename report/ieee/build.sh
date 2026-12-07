#!/usr/bin/env bash
: <<'DOC'
Build the IEEE report PDF from report/*.md (through md2tex.py), report/figures.md,
report/ieee/tables/*.tex, and hand-written LaTeX sections (code_status.tex, conclusion.tex).
Uses tectonic if available, otherwise xelatex + bibtex.

  bash report/ieee/build.sh            (writes report/ieee/main.pdf and report/pdf/report.pdf)
DOC
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p gen
for f in abstract intro methods related_work_supersede limitations transfer; do
  python3 md2tex.py ../$f.md --sub > gen/$f.tex
done
CA=("Self-answer reward comparison")
ST=("Opposite update direction check")
args() { local o=$1; shift; for h in "$@"; do printf -- '%s\0%s\0' "$o" "$h"; done; }
xargs -0 python3 md2tex.py ../claim_a.md --sub < <(args --drop-heading "${CA[@]}") > gen/claim_a.tex
xargs -0 python3 md2tex.py ../claim_a.md --sub < <(args --only-heading "${CA[@]}") > gen/claim_a_app.tex
xargs -0 python3 md2tex.py ../staleness.md --sub < <(args --drop-heading "${ST[@]}") > gen/staleness.tex
xargs -0 python3 md2tex.py ../staleness.md --sub < <(args --only-heading "${ST[@]}") > gen/staleness_app.tex
python3 caps.py ../figures.md gen/caps.tex

TEC=${TECTONIC:-$HOME/stalestream-data/tex_env/bin/tectonic}
if [ -x "$TEC" ]; then
  "$TEC" -Z search-path=. main.tex
else
  xelatex -interaction=nonstopmode -halt-on-error main.tex
  bibtex main
  xelatex -interaction=nonstopmode -halt-on-error main.tex
  xelatex -interaction=nonstopmode -halt-on-error main.tex
fi
cp main.pdf ../pdf/report.pdf
