"""Put the current public demo address (last line of runs/transfer/demo_url_history) between <!--demo--> and <!--/demo--> (and in data-demo links) in README.md and docs/index.html.
Prints 'changed' when a file changed. The commit and push are done by hand (no unattended push)."""
import re
from pathlib import Path
url = Path("runs/transfer/demo_url_history").read_text().strip().splitlines()[-1].split("\t")[1]; changed = False
for p in (Path("README.md"), Path("docs/index.html"), Path("docs/easy.html")):
    s = p.read_text(encoding="utf-8"); t = re.sub(r"<!--demo-->.*?<!--/demo-->", f"<!--demo-->{url}<!--/demo-->", s); t = re.sub(r'data-demo href="[^"]*"', f'data-demo href="{url}"', t)
    if t != s: p.write_text(t, encoding="utf-8"); changed = True
print("changed" if changed else "same", url)
