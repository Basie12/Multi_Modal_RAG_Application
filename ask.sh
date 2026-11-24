#!/bin/bash
ask () {
  echo ""
  echo "═══════════════════════════════════════════════════════════"
  echo "Q: $1"
  echo "───────────────────────────────────────────────────────────"
  curl -s -X POST localhost:8000/v1/chat \
    -H 'content-type: application/json' \
    -d "$(python3 -c 'import json,sys; print(json.dumps({"question": sys.argv[1]}))' "$1")" \
  | python3 -c "
import json,sys
d = json.load(sys.stdin)
print(d['answer'])
print()
if d['abstained']:
    print('  ABSTAINED:', d['abstain_reason'])
for c in d['citations']:
    ref = f\"§ {c['section_ref']}\" if c['section_ref'] else c['content_type']
    print(f\"  [{c['marker']}] p.{c['page_no']}  {ref}  (score {c['score']:.2f})\")
print()
print(f\"  coverage {d['citation_coverage']:.2f} | grounded {d['grounded']} | \"
      f\"{d['retrieval_ms']:.0f}ms retrieval + {d['generation_ms']:.0f}ms gen | \"
      f\"{d['prompt_tokens']}/{d['completion_tokens']} tokens\")
"
}

# Usage:
#   ./ask.sh "your question"            ask one or more questions
#   ./ask.sh                            run the demo questions below
# Needs the API on localhost:8000 (docker compose up) with the corpus ingested.
if [ "$#" -gt 0 ]; then
  for q in "$@"; do ask "$q"; done
  exit 0
fi

ask "What is the recommended ELIQUIS dose for nonvalvular atrial fibrillation, and when is it reduced?"
ask "In ROCKET AF, what was the major bleeding hazard ratio for XARELTO versus warfarin?"
ask "How should KEYTRUDA be modified for Grade 2 pneumonitis?"
ask "What is the price of a 30-day supply of ELIQUIS?"   # in no label: should refuse
