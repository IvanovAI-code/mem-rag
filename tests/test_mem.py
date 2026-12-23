import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
import mem


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    # вместо модели считаем буквы, чтоб тесты шли без ollama
    def fake(cfg, texts):
        calls.append(len(texts))
        v = np.array([[t.lower().count(a) + 0.01 for a in "абвгдежзиклмнопрстуфхцчшы"] for t in texts], np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    calls = []
    monkeypatch.setattr(mem, "embed", fake)
    notes = tmp_path / "notes"
    notes.mkdir()
    return {"db": tmp_path / "t.db", "model": "fake", "calls": calls, "notes": notes,
            "source": [{"name": "заметки", "path": notes}]}


def write(cfg, name, text):
    (cfg["notes"] / name).write_text(text, encoding="utf-8")


def test_finds_other_word_ending(cfg):
    write(cfg, "a.md", "# Короба\nсчитаем объём короба")
    write(cfg, "b.md", "# Обед\nсуп и хлеб")
    mem.index(cfg)
    assert mem.search(cfg, "расчёт коробов", mode="words")[0]["path"].endswith("a.md")


def test_unchanged_chunks_are_not_embedded_again(cfg):
    write(cfg, "a.md", "# Раз\nпервый\n# Два\nвторой")
    mem.index(cfg)
    write(cfg, "a.md", "# Раз\nпервый\n# Два\nвторой, но другой")
    cfg["source"][0]["name"] = "другое"  # mtime может совпасть, а источник точно поменялся
    mem.index(cfg)
    assert cfg["calls"] == [2, 1]


def test_deleted_file_disappears(cfg):
    write(cfg, "a.md", "секретный пирог")
    mem.index(cfg)
    (cfg["notes"] / "a.md").unlink()
    mem.index(cfg)
    assert mem.search(cfg, "пирог") == []


def test_replaced_goes_below_new(cfg):
    write(cfg, "old.md", "---\nstatus: replaced\n---\n# Касса\nкакая касса: старая")
    write(cfg, "new.md", "# Касса\nкакая касса: новая, работает лучше и умеет списывать молоко")
    mem.index(cfg)
    found = mem.search(cfg, "какая касса старая")
    assert [r["old"] for r in found] == [False, True]


@pytest.mark.parametrize("line", ["- Статус: заменено 12.05", "status: replaced", "**Статус:** заменён"])
def test_status_line_inside_section(line):
    parts = mem.split(f"# Старое\nтекст\n{line}\n# Новое\nтекст", "x")
    assert [old for *_, old in parts] == [1, 0]


def test_word_replaced_in_plain_text_is_not_status():
    assert mem.split("заменено стекло в окне", "x")[0][2] == 0


def test_long_text_is_cut_without_loss():
    text = " ".join(f"Предложение номер {i}." for i in range(300))
    parts = mem.split(text, "x")
    assert len(parts) > 1
    assert max(len(t) for _, t, _ in parts) <= mem.CHUNK + 1
    assert "".join("".join(t.split()) for _, t, _ in parts) == "".join(text.split())


def test_works_by_words_when_ollama_is_down(cfg, monkeypatch):
    write(cfg, "a.md", "пирог с вишней")
    mem.index(cfg)

    def down(*_):
        raise ConnectionRefusedError

    monkeypatch.setattr(mem, "embed", down)
    assert mem.search(cfg, "пирог")[0]["path"].endswith("a.md")


def test_new_model_drops_old_vectors(cfg):
    write(cfg, "a.md", "пирог")
    mem.index(cfg)
    cfg["model"] = "other"
    assert mem.index(cfg)[0] == 1


def test_query_with_symbols_does_not_break(cfg):
    write(cfg, "a.md", 'цена "пирога" - 100')
    mem.index(cfg)
    assert mem.search(cfg, 'пирога" OR (*', mode="words")
    assert mem.search(cfg, "?!", mode="words") == []


def test_chats_do_not_push_out_decisions(cfg):
    (cfg["notes"] / "chats").mkdir()
    cfg["source"] = [{"name": "чаты", "path": cfg["notes"] / "chats"}, {"name": "решения", "path": cfg["notes"]}]
    for i in range(40):
        write(cfg, f"chats/{i}.md", "касса касса касса")
    write(cfg, "decision.md", "выбрали новую: касса теперь другая, со списанием молока")
    mem.index(cfg)
    found = mem.search(cfg, "касса", k=100, mode="words")
    assert len(found) == mem.PER_SOURCE + 1
    assert "решения" in [r["source"] for r in found]


def test_lower_moves_exactly_that_many_places(cfg):
    (cfg["notes"] / "chats").mkdir()
    cfg["source"] = [{"name": "чаты", "path": cfg["notes"] / "chats", "lower": 2},
                     {"name": "решения", "path": cfg["notes"]}]
    write(cfg, "chats/best.md", "касса касса касса касса")
    for i in range(1, 5):
        write(cfg, f"{i}.md", "касса " + "пирог " * i)
    mem.index(cfg)
    found = mem.search(cfg, "касса", mode="words")
    assert [r["source"] for r in found].index("чаты") == 2


def test_wrong_folder_does_not_wipe_index(cfg):
    write(cfg, "a.md", "пирог")
    mem.index(cfg)
    cfg["source"][0]["path"] = cfg["notes"] / "нет такой"
    with pytest.raises(FileNotFoundError):
        mem.index(cfg)
    assert mem.search(cfg, "пирог")


def test_line_without_dots_is_cut_too():
    parts = mem.split("слово" * 10_000, "x")
    assert max(len(t) for _, t, _ in parts) <= mem.CHUNK
    assert "".join(t for _, t, _ in parts) == "слово" * 10_000


def test_huge_query_is_cut_before_model(cfg, monkeypatch):
    write(cfg, "a.md", "пирог")
    mem.index(cfg)
    sent = []
    fake = mem.embed
    monkeypatch.setattr(mem, "embed", lambda cfg, texts: sent.extend(texts) or fake(cfg, texts))
    mem.search(cfg, "x" * 100_000)
    assert max(map(len, sent)) == mem.QUERY


def test_comment_in_code_is_not_header():
    parts = mem.split("# Бэкап\n```bash\n# остановить базу\ndocker stop db\n```\n", "x")
    assert [h for h, *_ in parts] == ["Бэкап"]


def test_header_without_text_is_kept():
    parts = mem.split("# Решения\n## Переезжаем на Postgres\n## Меняем кассу\n", "x")
    assert [t for _, t, _ in parts] == ["Переезжаем на Postgres", "Меняем кассу"]


def test_status_covers_whole_long_section():
    parts = mem.split("# Касса\nстатус: заменено\n" + "старые правила\n" * 300, "x")
    assert len(parts) > 1 and all(old for *_, old in parts)


def test_bom_folder_and_broken_link(cfg):
    (cfg["notes"] / "a.md").write_bytes("\ufeff---\nstatus: replaced\n---\n# Касса\nстарая".encode())
    (cfg["notes"] / "dir.md").mkdir()
    (cfg["notes"] / "link.md").symlink_to("nowhere")
    assert mem.index(cfg)[0] == 1
    assert mem.search(cfg, "касса")[0]["old"]
