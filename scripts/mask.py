"""Masks secrets in text written to files others read (timeline, Drive notes, chat log export).
The secret patterns live outside the repository, in ~/.config/ddakji-monitor/mask.json: a JSON list of [regex, replacement].
API-key and token shapes are masked always."""
import json, re
from pathlib import Path

_F = Path.home() / ".config/ddakji-monitor/mask.json"
RULES = [(re.compile(a), b) for a, b in (json.loads(_F.read_text()) if _F.exists() else [])]
RULES += [(re.compile(r"sk-[A-Za-z0-9_\-]{16,}"), "[API키]"), (re.compile(r"gh[opsu]_[A-Za-z0-9]{20,}|github_pat_\w{20,}"), "[토큰]"),
          (re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com\S*"), "[터널주소]")]

def mask(t):
    for p, r in RULES: t = p.sub(r, t)
    return t
