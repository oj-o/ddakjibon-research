#!/usr/bin/env bash
# Pushes the research progress to GitHub as log commits: every hour (or once with "once"), if anything changed,
# appends the queue state to PROGRESS_LOG.md, commits on the current branch and pushes to origin.
# Before each commit the staged files are scanned for secrets (mask-file patterns, token shapes, tunnel URLs);
# on a hit nothing is committed and the loop stops, leaving a note in data/git_progress.log.
cd "$(dirname "$0")/.." || exit 1
LOG=data/git_progress.log
step() {
  now=$(TZ=Asia/Seoul date '+%Y-%m-%d %H:%M')
  git add -A
  if git diff --cached --quiet; then echo "$now no change" >> $LOG; return 0; fi
  {
    echo; echo "## $now"; echo
    cur=$(cut -f3 data/queue.current 2>/dev/null | grep -oE 'scripts/[a-z_]+\.py[^>]*' | head -1)
    [ -n "$cur" ] && echo "- 실행 중: \`$cur\`"
    echo "- 최근 완료:"
    tail -3 data/queue.done 2>/dev/null | grep -oE '^(ok|fail|skipped)[^>]*' | sed -E 's/PYTORCH_CUDA_ALLOC_CONF=\S+ //; s/\.venv-dh\/bin\/python //; s/^/  - /'
    echo "- 바뀐 파일: $(git diff --cached --name-only | wc -l)개"
  } >> PROGRESS_LOG.md
  git add PROGRESS_LOG.md
  pats=$(python3 -c 'import json,pathlib;p=pathlib.Path.home()/".config/ddakji-monitor/mask.json";print("|".join(a for a,_ in json.loads(p.read_text())) if p.exists() else "")')
  re='gh[opsu]_[A-Za-z0-9]{20,}|github_pat_|sk-[A-Za-z0-9_-]{20,}|trycloudflare\.com|BEGIN [A-Z ]*PRIVATE KEY'
  [ -n "$pats" ] && re="$re|$pats"
  hits=$(git diff --cached --name-only -z -- . ":!scripts/git_progress.sh" | xargs -0 -r grep -lIP "$re" 2>/dev/null)
  big=$(git diff --cached --name-only -z | xargs -0 -r find 2>/dev/null -maxdepth 0 -size +20M)
  if [ -n "$hits$big" ]; then
    git reset -q
    echo "$now STOP: secret or big file, nothing pushed: $hits $big" >> $LOG; return 1
  fi
  git commit -q -m "Progress log $now" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" &&
    git push -q origin HEAD >> $LOG 2>&1 && echo "$now pushed $(git rev-parse --short HEAD)" >> $LOG
}
if [ "$1" = once ]; then step; exit; fi
while true; do step || exit 1; sleep 3600; done
