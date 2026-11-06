#!/bin/bash
ask () {
  echo ""
  echo "═══════════════════════════════════════════════════════════"
  echo "Q: $1"
  echo "───────────────────────────────────────────────────────────"
  curl -s -X POST localhost:8000/v1/chat \
    -H 'content-type: application/json' \
    -d "{\"question\":\"$1\"}" \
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

ask "How much does NASA pay SpaceX when the first milestone is accepted?"
ask "How long does NASA have to accept a milestone, and when is payment due?"
ask "What happens to NASA's liability if it terminates the agreement unilaterally?"
ask "How are disputes between NASA and SpaceX escalated?"
ask "What is the late-delivery penalty rate?"
