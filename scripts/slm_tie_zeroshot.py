"""Study ⑪ stage C-b baseline: pair-given tie type with NO training (prompt only), for the candidate base models. Each of the 15 types is
scored by the model's log-probability of the type's name after the prompt (mean per token and sum both kept); the best one is the answer.
No generation, so no format errors. Reads data/slm/tie_items.jsonl; appends data/slm/tie_zeroshot.jsonl (one line per model, resumable).
GPU memory capped at 20 GB. Run: PYTHONHASHSEED=0 PYTHONPATH=scripts .venv-dh/bin/python scripts/slm_tie_zeroshot.py [model ...]"""
import json, sys, time
from pathlib import Path
import numpy as np, torch
import ml_compare  # noqa: F401  (applies the Kanana config-validator patch)
from transformers import AutoModelForCausalLM, AutoTokenizer

HUB = Path.home() / ".cache/huggingface/hub"; OUT = Path("data/slm/tie_zeroshot.jsonl")
MODELS = {"Kanana-1.5-2.1B": "models--kakaocorp--kanana-1.5-2.1b-instruct-2505", "Midm-2.0-Mini": "models--K-intelligence--Midm-2.0-Mini-Instruct", "Qwen3-0.6B": "models--Qwen--Qwen3-0.6B"}
TYPES = ["어버이와 자식", "해침", "도움", "부부", "주인과 하인", "동기간", "벗", "정혼·연인", "전쟁 상대", "군신", "상관과 부하", "스승과 제자", "친척", "첩과 남편", "기타"]
ASK = "다음은 옛 소설의 한 대목이다.\n\n{p}\n\n이 대목에서 '{a}'와(과) '{b}'의 관계는 다음 가운데 무엇인가: " + ", ".join(TYPES) + ".\n관계: "


@torch.no_grad()
def score(net, tok, prompt, chat=False):
    """(sum, mean) log-probability of each type name after the prompt; logits only for the last positions (one sequence at a time).
    chat: the question goes in the model's chat template as the user turn, and the type name is the start of the reply."""
    if chat:
        q = prompt.rsplit("\n관계: ", 1)[0] + "\n관계 이름만 답하라."; kw = {"enable_thinking": False} if "enable_thinking" in (tok.chat_template or "") else {}
        head = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, tokenize=True, **kw)
        head = head["input_ids"] if isinstance(head, dict) or hasattr(head, "keys") else list(head)
    else: head = tok(prompt, add_special_tokens=True)["input_ids"]
    out = []
    for t in TYPES:
        cont = tok(t, add_special_tokens=False)["input_ids"]; x = torch.tensor([head + cont], device="cuda")
        lp = torch.log_softmax(net(input_ids=x, logits_to_keep=len(cont) + 1).logits[0, :-1].float(), -1)
        v = lp[torch.arange(len(cont), device="cuda"), torch.tensor(cont, device="cuda")]; out.append((float(v.sum()), float(v.mean())))
    return out


def main():
    torch.cuda.set_per_process_memory_fraction(20 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    items = [json.loads(l) for l in open("data/slm/tie_items.jsonl", encoding="utf-8")]
    done = {json.loads(l)["model"] for l in OUT.open()} if OUT.exists() else set()
    for name in (sys.argv[1:] or list(MODELS)):
        if name in done: continue
        t0 = time.time(); snap = next((HUB / MODELS[name] / "snapshots").iterdir()); tok = AutoTokenizer.from_pretrained(snap)
        net = AutoModelForCausalLM.from_pretrained(snap, dtype=torch.bfloat16).cuda().eval(); torch.cuda.reset_peak_memory_stats(); res = []
        for it in items:
            r = dict(fold=it["fold"], gold=it["gold"])
            for tag, chat in (("", False), ("chat_", True)):
                sc = score(net, tok, ASK.format(p=it["passage"], a=it["a"], b=it["b"]), chat)
                r[tag + "by_sum"] = TYPES[int(np.argmax([s for s, _ in sc]))]; r[tag + "by_mean"] = TYPES[int(np.argmax([m for _, m in sc]))]
            res.append(r)
        acc = lambda rs, k: round(float(np.mean([r[k] == r["gold"] for r in rs])), 3)
        f0 = [r for r in res if r["fold"] == 0]
        row = dict(model=name, items=len(res), acc_all_sum=acc(res, "by_sum"), acc_all_mean=acc(res, "by_mean"), acc_fold0_sum=acc(f0, "by_sum"), acc_fold0_mean=acc(f0, "by_mean"),
                   chat_acc_all_sum=acc(res, "chat_by_sum"), chat_acc_all_mean=acc(res, "chat_by_mean"), chat_acc_fold0_sum=acc(f0, "chat_by_sum"), chat_acc_fold0_mean=acc(f0, "chat_by_mean"),
                   peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2), seconds=round(time.time() - t0), answers=res)
        with OUT.open("a", encoding="utf-8") as f: f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(name, {k: v for k, v in row.items() if k != "answers"}, flush=True); del net; torch.cuda.empty_cache()


if __name__ == "__main__": main()
