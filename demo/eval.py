"""замер: нашёлся ли нужный файл. python demo/eval.py"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
import mem

MODES = [
    ("только слова", {"mode": "words"}),
    ("только смысл", {"mode": "sense"}),
    ("вместе, без статуса", {"use_status": False}),
    ("вместе + статус", {}),
]


def main():
    # своя база, чтоб замер не зависел от ваших настроек
    cfg = mem.load_config(HERE.parent / "mem.toml")
    cfg["db"] = HERE.parent / "data" / "demo.db"
    for s in cfg["source"]:
        s["path"] = HERE / "notes"
    mem.index(cfg)
    groups = json.loads((HERE / "questions.json").read_text(encoding="utf-8"))
    print("| режим | " + " | ".join(f"{g}: первым | {g}: в топ-3" for g in groups) + " |")
    print("|---" * (1 + 2 * len(groups)) + "|")
    for name, options in MODES:
        row, missed = [], []
        for group in groups.values():
            first = top3 = 0
            for q, want in group:
                got = [Path(r["path"]).stem for r in mem.search(cfg, q, 3, **options)]
                first += got[:1] == [want]
                top3 += want in got
                if got[:1] != [want]:
                    missed.append(f"  {q} -> {got}, ждали {want}")
            row += [f"{first}/{len(group)}", f"{top3}/{len(group)}"]
        print(f"| {name} | " + " | ".join(row) + " |")
        if "-v" in sys.argv:
            print("\n".join(missed), file=sys.stderr)

    # ради чего все затевалось: сколько текста уходит агенту
    base = sum(len(p.read_text(encoding="utf-8")) for p, _ in mem.find_files(cfg).values())
    asked = [q for group in groups.values() for q, _ in group]
    answer = sum(len(mem.show(r)) for q in asked for r in mem.search(cfg, q, 3)) // len(asked)
    print(f"\nвся база: {base} знаков, ответ из трёх кусков: в среднем {answer}")


if __name__ == "__main__":
    main()
