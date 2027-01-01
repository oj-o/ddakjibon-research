"""Study ⑪ §4/§9: the release SLM = the fold-0 run of the A4 winner's setting with the lowest test BPC (its training books are all books
but the 63 test books). Copies its trained parts to runs/slm/release/adapter.pt and writes card.json and README.md (the model card).
Stops when A4 is not decided. Run from the repository root: .venv-dh/bin/python scripts/slm_release.py [RUN]
RUN names the release run directly when a later pre-registered verdict changed it (F11, 01-01: F10-8b-lr1e4-s3)."""
import json, shutil, sys, time
from pathlib import Path
sys.path.insert(0, "scripts")
import slm_common as sc

F11_SEEDS = ("F10-8b-lr1e4-s1", "F7-8b-lr1e4-s2", "F10-8b-lr1e4-s3")
OUT = Path("runs/slm/release"); dec = json.loads(Path("data/slm/decision.json").read_text(encoding="utf-8")); a4 = dec.get("A4", {})
if a4.get("status") != "decided": sys.exit(f"A4 is {a4.get('status', 'missing')}: no release yet")
same = lambda c: {k: v for k, v in c.items() if k != "seed"} == {k: v for k, v in a4["config"].items() if k != "seed"}
rows = [json.loads(l) for l in open("data/slm/select.jsonl", encoding="utf-8")]
cand = [r for r in rows if r.get("status") == "done" and same(r["config"]) and r["config"].get("fold", 0) == 0 and not r.get("smoke")]
best = min(cand, key=lambda r: r["bpc_mean"])
if len(sys.argv) > 1:                  # a run named by a pre-registered rule (F11, 01-01: lr 1e-4 better across folds -> F10-8b-lr1e4-s3)
    best = next(r for r in rows if r["key"] == sys.argv[1] and r.get("status") == "done"); cand = [r for r in rows if r.get("status") == "done" and r["key"] in F11_SEEDS] or [best]
src = Path("runs/slm") / f"{best['key']}.pt"
OUT.mkdir(parents=True, exist_ok=True); shutil.copy(src, OUT / "adapter.pt")
chars = sc.vocab(best["config"]["model"]) if best["config"]["rep"] == "R3" else []
card = dict(made=time.strftime("%F %T"), source_run=best["key"], config=best["config"], base_model=sc.MODELS[best["config"]["model"]], snapshot=str(sc.snapshot(best["config"]["model"]).name),
            new_tokens=len(chars), new_chars=chars, seeds={r["key"]: r["bpc_mean"] for r in cand},
            tests={k: best.get(k) for k in ("bpc_mean", "follow", "t3", "t4", "copied", "repair")}, train_books=best.get("train_books"), test_books=best.get("books"),
            trainable=best.get("trainable"), steps=best.get("steps"), best_step=best.get("best_step"), train_seconds=best.get("train_seconds"))
(OUT / "card.json").write_text(json.dumps(card, ensure_ascii=False, indent=1), encoding="utf-8")
cfg = best["config"]
(OUT / "README.md").write_text(f"""# 딱지본 SLM 연구용 판 (연구 ⑪)

- **바탕 모델:** {card['base_model']} (스냅숏 {card['snapshot']})
- **적응:** 모든 *_proj에 LoRA r={cfg['r']}, 옛 한글 표현 {cfg['rep']}(새 토큰 {len(chars)}개: PUA 옛 한글과 쪼개지던 현대 음절, 조각 평균으로 시작해 새 행만 학습)
- **학습:** 연구 ⑥ 첫 겹의 학습 책 {card['train_books']}권(시험 책 63권을 뺀 모든 책, 한자·쪽 표시 제거, 제목어 ○), 512토큰 구간 16개 묶음, 최대 4회독, 조기 종료(가장 좋은 걸음 {card['best_step']}/{card['steps']})
- **고른 까닭:** A4 승자 설정의 첫 겹 실행 가운데 시험 BPC가 가장 낮은 시드({best['key']}). 시드별 BPC: {card['seeds']}
- **시험(첫 겹 시험 책 63권):** BPC {card['tests']['bpc_mean']}, 이야기 잇기 {card['tests']['follow']}, 옛 표기 고르기 {card['tests']['t3']}, 혼동 짝 {card['tests']['t4']}, 베끼기 {card['tests']['copied']}
- **파일:** adapter.pt(학습된 부분만: LoRA, 새 토큰 행), card.json(설정·새 글자 목록·시험 값)
- **불러오기:** `scripts/slm_distill.py`의 `model("slm")`이 바탕 모델에 이 판을 얹는다.
- **한계:** 연구용이다. 바탕 모델의 사용 조건을 따른다. 시험 책 밖의 자료, 특히 1910~30년대 밖의 글에는 시험하지 않았다.
""", encoding="utf-8")
print(json.dumps({k: card[k] for k in ("source_run", "config", "tests", "seeds")}, ensure_ascii=False))
