"""Study ⑪: the release SLM in a form for others: adapter.safetensors (no pickle) + card.json + a model card, in runs/slm/public/.
The base model is not copied (download it from Hugging Face: kakaocorp/kanana-1.5-8b-instruct-2505 at the card's snapshot).
    python scripts/export_public.py [release folder]"""
import json, shutil, sys
from pathlib import Path
import torch
from safetensors.torch import save_file

src = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/slm/release"); out = Path("runs/slm/public"); out.mkdir(parents=True, exist_ok=True)
state = torch.load(src / "adapter.pt", map_location="cpu", weights_only=False); state.pop("_extra", None)
save_file({k: v.contiguous() for k, v in state.items()}, out / "adapter.safetensors", metadata={"format": "pt", "base": "kakaocorp/kanana-1.5-8b-instruct-2505"})
card = json.loads((src / "card.json").read_text(encoding="utf-8")); card["base_model_id"] = "kakaocorp/kanana-1.5-8b-instruct-2505"
(out / "card.json").write_text(json.dumps(card, ensure_ascii=False, indent=1), encoding="utf-8")
shutil.copy("ddakjibon_slm/MODEL_CARD.md", out / "README.md")
print(out, sorted(p.name for p in out.iterdir()), sum(v.numel() for v in state.values()))
