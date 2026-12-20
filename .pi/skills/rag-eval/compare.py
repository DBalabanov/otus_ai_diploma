"""Сводка полного замера OTUS и изменения с прошлого запуска приложения."""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[3]
READ_ERRORS = (OSError, ValueError, KeyError, TypeError)


def load_result(path, questions):
    result = json.loads(path.read_text(encoding="utf-8"))
    if result["model"] != "qwen3:8b" or result["questions"] != "questions.jsonl":
        raise ValueError("другая модель или набор вопросов")
    if not isinstance(result["baseline"], bool) or not result["name"]:
        raise ValueError("неизвестный вариант")

    rows = {r["id"]: r for r in result["rows"]}
    if len(rows) != len(result["rows"]) or rows.keys() != questions.keys():
        raise ValueError("неполный набор вопросов, лишние или повторяющиеся ID")
    for key, q in questions.items():
        r = rows[key]
        expected = (q["question"], q["type"], q["answer"])
        if (r["question"], r["type"], r["expected"]) != expected:
            raise ValueError(f"{key}: изменился вопрос или эталон")
        if not isinstance(r["answer"], str) or not isinstance(r["ok"], bool):
            raise TypeError(f"{key}: неверный формат ответа или оценки")
        if r["error"] and r["ok"]:
            raise ValueError(f"{key}: некорректная оценка ответа")
        if not result["baseline"] and r["logged"] is not True:
            raise ValueError(f"{key}: отсутствует запись в журнале приложения")
        if not result["baseline"] and q.get("sources"):
            if not 0 <= r["search"] <= 1:
                raise ValueError(f"{key}: неверная оценка поиска")
        elif r["search"] is not None:
            raise ValueError(f"{key}: поиск не измеряется")

    summary = result["summary"]
    if not isinstance(summary["tokens"], int) or summary["tokens"] <= 0:
        raise ValueError("нет учтённых токенов, проверьте прокси")
    correct = sum(r["ok"] for r in rows.values())
    if summary["correct"] != round(100 * correct / len(rows)):
        raise ValueError("процент верных ответов не соответствует строкам")
    scores = [r["search"] for r in rows.values() if r["search"] is not None]
    search = round(100 * mean(scores)) if scores else None
    if summary["search"] != search or summary["seconds"] < 0:
        raise ValueError("неверная сводка времени или поиска")
    return {**result, "path": path, "rows": rows, "correct": correct}


def previous_result(path, questions):
    # Время в имени файла точнее поля date и не меняется при клонировании.
    for other in sorted(path.parent.glob("*.json"), reverse=True):
        if other.name[:19] >= path.name[:19]:
            continue
        try:
            datetime.strptime(other.name[:19], "%Y-%m-%d_%H-%M-%S")
            previous = load_result(other, questions)
        except READ_ERRORS as error:
            print(f"Пропущен {other.name}: {error}", file=sys.stderr)
            continue
        if not previous["baseline"]:
            return previous
    return None


def accuracy(result):
    percent = result["summary"]["correct"]
    return f"{result['correct']} из {len(result['rows'])} ({percent}%)"


def report(current, previous):
    print(f"{current['name']}: верно {accuracy(current)}")
    print("\n| Замер | Верно | Поиск в топ-5 | Медиана, с | Токенов на вопрос |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for label, run in (("Прошлый", previous), ("Текущий", current)):
        if not run:
            continue
        s = run["summary"]
        search = "не измерялся" if s["search"] is None else f"{s['search']}%"
        print(
            f"| {label}: [{run['name']}]({run['path']}) | {accuracy(run)} | {search} "
            f"| {s['seconds']} | {s['tokens']} |"
        )

    errors = [
        f"{key}: {r['error']}" for key, r in current["rows"].items() if r["error"]
    ]
    print("\nОшибки:", "; ".join(errors) or "нет")
    if not previous:
        print("Предыдущего сопоставимого замера приложения нет.")
        return

    better, worse, search_changes = [], [], []
    for key, new in current["rows"].items():
        old = previous["rows"][key]
        if old["ok"] != new["ok"]:
            (better if new["ok"] else worse).append(key)
        a, b = old["search"], new["search"]
        if a is not None and b is not None and a != b:
            search_changes.append(f"{key}: {a:.0%} → {b:.0%}")
    delta = current["correct"] - previous["correct"]
    print("Изменение числа верных ответов:", f"{delta:+d}" if delta else "0")
    print("Стали верными:", ", ".join(better) or "нет")
    print("Стали неверными:", ", ".join(worse) or "нет")
    if not previous["baseline"]:
        print("Изменения поиска:", "; ".join(search_changes) or "нет")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path, help="новый JSON из eval_results/")
    path = parser.parse_args().result
    try:
        lines = (ROOT / "questions.jsonl").read_text(encoding="utf-8").splitlines()
        items = [json.loads(line) for line in lines if line.strip()]
        questions = {q["id"]: q for q in items}
        if not questions or len(questions) != len(items):
            raise ValueError("в questions.jsonl нет вопросов или повторяются ID")
        datetime.strptime(path.name[:19], "%Y-%m-%d_%H-%M-%S")
        current = load_result(path, questions)
        if current["baseline"]:
            raise ValueError("нужен замер приложения, а не grep")
        report(current, previous_result(path, questions))
    except READ_ERRORS as error:
        sys.exit(f"Не удалось проверить {path}: {error}")


if __name__ == "__main__":
    main()
