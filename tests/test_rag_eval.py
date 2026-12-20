import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SIMPLE = ROOT / "eval_results/2026-12-20_16-07-36_simple.json"
GREP = ROOT / "eval_results/2026-12-14_00-04-39_grep.json"


@pytest.fixture
def skill(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / ".pi/skills/rag-eval"))
    import compare

    return compare


def test_first_run_ignores_grep(skill, tmp_path, monkeypatch, capsys):
    for path in (SIMPLE, GREP):
        (tmp_path / path.name).write_bytes(path.read_bytes())
    monkeypatch.setattr(sys, "argv", ["compare.py", str(tmp_path / SIMPLE.name)])
    skill.main()
    out = capsys.readouterr().out
    assert out.startswith("simple: верно 16 из 26 (62%)")
    assert "Предыдущего сопоставимого замера приложения нет" in out
    assert "Q15: HTTP Error 502" in out


def test_archived_answers(skill, capsys):
    lines = (ROOT / "questions.jsonl").read_text(encoding="utf-8").splitlines()
    questions = {q["id"]: q for q in map(json.loads, lines)}
    skill.report(
        skill.load_result(SIMPLE, questions), skill.load_result(GREP, questions)
    )
    out = capsys.readouterr().out
    assert "18 из 26 (69%) | не измерялся" in out
    assert "16 из 26 (62%) | 48%" in out
    assert "Стали верными: Q22\n" in out
    assert "Стали неверными: Q6, Q12, Q15\n" in out
    assert "Изменения поиска" not in out


def test_same_accuracy_different_answers(skill, tmp_path, monkeypatch, capsys):
    def save(second, result):
        path = tmp_path / f"2026-12-20_17-00-{second:02d}_simple.json"
        path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        return path

    result = json.loads(SIMPLE.read_text(encoding="utf-8"))
    save(6, result)  # Позже текущего замера.
    save(1, result)
    previous = save(2, result)
    partial = save(3, {**result, "rows": result["rows"][:1]})
    broken = save(4, {})
    rows = {r["id"]: r for r in result["rows"]}
    rows["Q1"]["ok"], rows["Q6"]["ok"] = False, True
    rows["Q2"]["search"], rows["Q5"]["search"] = 0, 1
    result["rows"].reverse()
    current = save(5, result)
    monkeypatch.setattr(sys, "argv", ["compare.py", str(current)])
    skill.main()
    out, err = capsys.readouterr()
    assert previous.name in out and partial.name in err and broken.name in err
    assert "Изменение числа верных ответов: 0" in out
    assert "Стали верными: Q6\n" in out and "Стали неверными: Q1\n" in out
    assert "Q2: 100% → 0%" in out and "Q5: 0% → 100%" in out


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda d: d.update(model="другая"), "модель"),
        (lambda d: d["rows"].pop(), "неполный"),
        (lambda d: d["rows"].append(d["rows"][0]), "повторяющиеся"),
        (lambda d: d["rows"][0].update(question="?"), "вопрос"),
        (lambda d: d["rows"][0].update(expected="?"), "эталон"),
        (lambda d: d["rows"][0].update(logged=False), "журнале"),
        (lambda d: d["summary"].update(tokens=0), "прокси"),
        (lambda d: d["summary"].update(correct=100), "процент"),
    ],
)
def test_bad_current_result_is_not_replaced(
    skill, tmp_path, monkeypatch, change, reason
):
    (tmp_path / SIMPLE.name).write_bytes(SIMPLE.read_bytes())
    result = json.loads(SIMPLE.read_text(encoding="utf-8"))
    change(result)
    current = tmp_path / "2026-12-21_00-00-00_simple.json"
    current.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["compare.py", str(current)])
    with pytest.raises(SystemExit, match=reason):
        skill.main()
