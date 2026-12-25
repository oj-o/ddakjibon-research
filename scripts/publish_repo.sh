#!/bin/bash
# Commit the research files of this worktree and push them to https://github.com/oj-o/untit_1221 (branch main).
# Runs last in the GPU queue. DRY=1: stage, check and list only, then unstage.
# Before committing it refuses API keys, tokens, private keys, the monitor passphrase, private patterns (kept outside the repo) and files over 50 MB.
set -e
cd "$(dirname "$0")/.."
URL=https://github.com/oj-o/untit_1221.git
git remote get-url untit >/dev/null 2>&1 || git remote add untit "$URL"
git add -A
stop() { echo "blocked: $1"; git reset -q; exit 3; }
diff=$(git diff --cached -U0 --no-color)
grep -E -q 'sk-[A-Za-z0-9_-]{20,}' <<<"$diff" && stop "API key"
grep -E -q 'ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}' <<<"$diff" && stop "GitHub token"
grep -E -q 'BEGIN [A-Z ]*PRIVATE KEY' <<<"$diff" && stop "private key"
for f in ~/.config/ddakji-monitor/passphrase ~/.config/ddakji-monitor/private_patterns; do
  [ -s "$f" ] && while IFS= read -r p; do [ -n "$p" ] && grep -F -q -- "$p" <<<"$diff" && stop "private text from $(basename "$f")"; done < "$f"
done
big=$(git diff --cached --name-only --diff-filter=AM -z | xargs -0 -r stat -c '%s %n' | awk '$1 > 52428800 {print $2}' || true)
[ -n "$big" ] && stop "large files: $big"
echo "staged: $(git diff --cached --name-only | wc -l) files, $(git diff --cached --name-only --diff-filter=AM -z | xargs -0 -r stat -c %s | awk '{s+=$1} END {printf "%.1f MB", s/1e6}')"
if [ -n "$DRY" ]; then git diff --cached --name-only | sed 's|/[^/]*$||' | sort | uniq -c | sort -rn | head -30; git reset -q; exit 0; fi
name=$(git log -1 --format=%an); mail=$(git log -1 --format=%ae)
git diff --cached --quiet || git -c user.name="$name" -c user.email="$mail" commit -q -F - <<MSG
Ddakjibon research: studies, results and pages ($(date '+%F %H:%M'))

Detective-novel study, types and relations, boundary and reuse, narrative
models, model comparison, evaluation and monitoring methods, research
timeline and the media-art page. Corpus, model weights and runs are not
included (see .gitignore).

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
MSG
git push untit HEAD:main
