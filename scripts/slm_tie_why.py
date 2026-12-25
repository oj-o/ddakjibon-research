"""Study ⑪ stage C-b: why do the untrained models fail the pair-given tie type? Per model and scoring way (plain/chat × sum/mean):
how concentrated the answers are (share of the most chosen type, entropy against the gold's), accuracy by gold type, the main
confusions, and whether errors fall on neighbouring types (the pairs the two teachers themselves confuse, data/slm/ties_agree.json).
Reads data/slm/tie_zeroshot.jsonl; writes data/slm/tie_why.json and prints a summary. CPU only.
Run: PYTHONPATH=scripts .venv-dh/bin/python scripts/slm_tie_why.py"""
import collections, json, math
from pathlib import Path


def entropy(c):
    n = sum(c.values()); return -sum(v / n * math.log2(v / n) for v in c.values() if v)


def main():
    rows = [json.loads(l) for l in open("data/slm/tie_zeroshot.jsonl", encoding="utf-8")]
    near = {frozenset(x[:2]) for x in json.load(open("data/slm/ties_agree.json"))["whole_book"]["top_type_confusions"]}; out = {}
    for r in rows:
        A = r["answers"]; gold = collections.Counter(a["gold"] for a in A); res = {}
        for way in ("by_sum", "by_mean", "chat_by_sum", "chat_by_mean"):
            if way not in A[0]: continue
            pred = collections.Counter(a[way] for a in A); top, n = pred.most_common(1)[0]
            acc = {g: round(sum(a[way] == g for a in A if a["gold"] == g) / c, 3) for g, c in gold.most_common()}
            wrong = [(a["gold"], a[way]) for a in A if a[way] != a["gold"]]
            res[way] = dict(accuracy=round(sum(a[way] == a["gold"] for a in A) / len(A), 3), most_chosen=[top, round(n / len(A), 3)], answer_entropy=round(entropy(pred), 2),
                            gold_entropy=round(entropy(gold), 2), types_used=len(pred), acc_by_gold=acc, top_confusions=[[g, p, k] for (g, p), k in collections.Counter(wrong).most_common(6)],
                            errors_on_teacher_confusions=round(sum(frozenset((g, p)) in near for g, p in wrong) / max(1, len(wrong)), 3))
        out[r["model"]] = res
        best = max(res, key=lambda k: res[k]["accuracy"]); b = res[best]
        print(f"{r['model']}: 가장 나은 방식 {best} 정확도 {b['accuracy']}, 가장 많이 고른 답 {b['most_chosen']}, 쓴 종류 {b['types_used']}/15, 답 엔트로피 {b['answer_entropy']} (정답 {b['gold_entropy']}), 교사도 헷갈리는 짝에 떨어진 오류 {b['errors_on_teacher_confusions']}")
        for way, v in res.items(): print(f"    {way:13} 정확도 {v['accuracy']}  쏠림 {v['most_chosen']}  종류 {v['types_used']}")
    Path("data/slm/tie_why.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__": main()
