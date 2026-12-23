#!/usr/bin/env python3
"""mem-rag - память для ИИ-агента поверх обычных md-файлов

  python mem.py index            собрать индекс (потом обновляется сам)
  python mem.py "вопрос"         найти
  python mem.py "вопрос" -k 3 --mode words|sense|both
"""
import argparse
import json
import os
import re
import sqlite3
import sys
import tomllib
import urllib.request
from pathlib import Path

import numpy as np

CONFIG = Path(os.environ.get("MEM_CONFIG", Path(__file__).parent / "mem.toml"))
CHUNK = 1200
QUERY = 2000
PER_SOURCE = 15
OUTDATED = 5  # на сколько мест опускаем замененное

# "status: replaced" в шапке файла или "статус: заменено" в самом решении
REPLACED = re.compile(r"^[-*\s]*(?:status|статус)\W+(?:replaced|заменен|заменён)", re.I | re.M)


def load_config(path=CONFIG):
    path = Path(path)
    cfg = tomllib.loads(path.read_text(encoding="utf-8"))
    # пути считаем от конфига, а не от папки запуска. mcp-клиенты стартуют откуда попало
    cfg["db"] = path.parent / Path(cfg.get("db", "data/mem.db")).expanduser()
    for s in cfg["source"]:
        s["path"] = path.parent / Path(s["path"]).expanduser()
    return cfg


def connect(cfg):
    cfg["db"].parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(cfg["db"], timeout=60)
    c.executescript("""
        pragma journal_mode = wal;
        create table if not exists meta(model text);
        create table if not exists files(path text primary key, mtime real, source text);
        create table if not exists chunks(id integer primary key, path text, head text, text text, old int, vec blob);
        create virtual table if not exists fts using fts5(head, text);
    """)
    model = c.execute("select model from meta").fetchone()
    if model and model[0] != cfg["model"]:
        # у другой модели другие числа, старые с ними не сравнить
        c.executescript("delete from files; delete from chunks; delete from fts; delete from meta;")
        model = None
    if not model:
        c.execute("insert into meta values(?)", (cfg["model"],))
    c.commit()
    return c


def embed(cfg, texts):
    req = urllib.request.Request(
        cfg.get("ollama", "http://localhost:11434") + "/api/embed",
        # модель держим полчаса, иначе первый поиск тупит
        data=json.dumps({"model": cfg["model"], "input": texts, "keep_alive": "30m"}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        v = np.array(json.load(r)["embeddings"], dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def pieces(text):
    """режем по строкам, длинные - по предложениям, а если и точек нет, то просто по длине"""
    buf, out = "", []
    for line in text.splitlines():
        for part in re.split(r"(?<=[.!?])\s+", line) if len(line) > CHUNK else [line]:
            for i in range(0, len(part) or 1, CHUNK):
                bit = part[i:i + CHUNK]
                if len(buf) + len(bit) > CHUNK:
                    out.append(buf)
                    buf = ""
                buf += bit + "\n"
    return [p.strip() for p in out + [buf] if p.strip()]


def split(text, name):
    """один заголовок - один или несколько кусков"""
    front = re.match(r"---\n(.*?)\n---\n", text, re.S)
    old = bool(front and REPLACED.search(front[1]))
    sections, code = [(name, 0, [])], False
    for line in (text[front.end():] if front else text).splitlines():
        if line.lstrip().startswith("```"):
            code = not code
        # решетка внутри кода - это комментарий, а не заголовок
        if not code and re.match(r"#+ ", line):
            sections.append((line.lstrip("# ").strip(), len(line) - len(line.lstrip("#")), []))
        else:
            sections[-1][2].append(line)
    out = []
    for n, (head, level, lines) in enumerate(sections):
        body = "\n".join(lines).strip()
        last = n + 1 == len(sections) or sections[n + 1][1] <= level
        if not body and level and last:
            # бывает, что все решение записано прямо в заголовке
            body = head
        # статус относится ко всему разделу, даже если он разрезан на части
        out += [(head, p, int(old or bool(REPLACED.search(body)))) for p in pieces(body)]
    return out


def find_files(cfg):
    found = {}
    for s in cfg["source"]:
        if not s["path"].is_dir():
            # иначе опечатка в конфиге молча снесет весь источник из базы
            raise FileNotFoundError(f"нет папки {s['path']}, проверь mem.toml")
        for p in s["path"].glob(s.get("glob", "**/*.md")):
            # файл достается первому подошедшему источнику
            if p.is_file():
                found.setdefault(str(p.resolve()), (p, s["name"]))
    return found


def index(cfg, limit=None):
    c = connect(cfg)
    found = find_files(cfg)
    known = {p: (m, s) for p, m, s in c.execute("select path, mtime, source from files")}
    gone = known.keys() - found.keys()
    changed = [k for k, (p, s) in found.items() if known.get(k) != (p.stat().st_mtime, s)]
    if limit and len(changed) > limit:
        # отстали сильно - не держим человека, ищем по тому что есть
        print(f"индекс отстал на {len(changed)} файлов, запусти: python mem.py index", file=sys.stderr)
        return
    for path in gone:
        c.execute("delete from fts where rowid in (select id from chunks where path = ?)", (path,))
        c.execute("delete from chunks where path = ?", (path,))
        c.execute("delete from files where path = ?", (path,))
    c.commit()
    for path in changed:
        p, source = found[path]
        mtime = p.stat().st_mtime
        parts = split(p.read_text(encoding="utf-8-sig", errors="ignore"), p.stem)
        # старые вектора берем готовыми, считаем только новые куски - на слабом ноуте это решает
        ready = {(h, t): v for h, t, v in c.execute("select head, text, vec from chunks where path = ?", (path,))}
        new = [(h, t) for h, t, _ in parts if (h, t) not in ready]
        for i in range(0, len(new), 8):
            batch = new[i:i + 8]
            for key, v in zip(batch, embed(cfg, [f"{p.stem} / {h}\n{t}" for h, t in batch])):
                ready[key] = v.tobytes()
        c.execute("delete from fts where rowid in (select id from chunks where path = ?)", (path,))
        c.execute("delete from chunks where path = ?", (path,))
        for h, t, old in parts:
            row = c.execute("insert into chunks(path, head, text, old, vec) values(?,?,?,?,?)",
                            (path, h, t, old, ready[h, t])).lastrowid
            c.execute("insert into fts(rowid, head, text) values(?,?,?)", (row, h, t))
        c.execute("insert or replace into files values(?,?,?)", (path, mtime, source))
        # пишем после каждого файла: оборвалось - продолжит с того же места
        c.commit()
    return len(changed), len(gone), c.execute("select count(*) from chunks").fetchone()[0]


def top(rows):
    """rows - (id, источник) от лучшего к худшему"""
    # без лимита длинные чаты забивают все места, и решения до выдачи не доходят
    seen, out = {}, []
    for i, source in rows:
        seen[source] = seen.get(source, 0) + 1
        if seen[source] <= PER_SOURCE:
            out.append(i)
    return out


def by_words(c, query):
    # режем окончания, чтоб "короба" и "коробов" находились вместе
    words = [w[:max(4, len(w) - 2)] if len(w) > 5 else w for w in re.findall(r"\w+", query.lower()) if len(w) > 2]
    if not words:
        return []
    match = " OR ".join(f'"{w}"*' for w in words)
    return top(c.execute("""select c.id, source from fts join chunks c on c.id = fts.rowid join files f on f.path = c.path
                            where fts match ? order by bm25(fts) limit 3000""", (match,)))


def by_sense(c, cfg, query):
    rows = c.execute("select c.id, source, vec from chunks c join files f on f.path = c.path").fetchall()
    if not rows:
        return []
    q = embed(cfg, [query])[0]
    matrix = np.frombuffer(b"".join(v for *_, v in rows), dtype=np.float32).reshape(len(rows), -1)
    return top(rows[i][:2] for i in np.argsort(-(matrix @ q)))


def search(cfg, query, k=5, mode="both", use_status=True):
    # вопрос на 100 тысяч букв съел 4 гб и повесил мне ноут
    query = query[:QUERY]
    c = connect(cfg)
    lists = []
    if mode != "sense":
        lists.append((by_words(c, query), cfg.get("words_weight", 0.4) if mode == "both" else 1))
    if mode != "words":
        try:
            lists.append((by_sense(c, cfg, query), 1))
        except OSError as e:
            if mode == "sense":
                raise
            # лучше найти по словам, чем не найти ничего
            print(f"ollama не отвечает ({e}), ищу только по словам", file=sys.stderr)

    # складываем места, а не баллы: у bm25 и косинуса разные шкалы
    score = {}
    for ids, weight in lists:
        for place, i in enumerate(ids):
            score[i] = score.get(i, 0) + weight / (60 + place)

    # опускаем на пару мест, а не умножаем баллы: пробовал множители, 0.9 роняло верный ответ сразу на 7 мест
    lower = {s["name"]: s.get("lower", 0) for s in cfg["source"]}
    found = []
    for place, i in enumerate(sorted(score, key=score.get, reverse=True)):
        path, head, text, old, source = c.execute(
            "select c.path, head, text, old, source from chunks c join files f on f.path = c.path where id = ?",
            (i,)).fetchone()
        down = lower.get(source, 0) + (OUTDATED if old and use_status else 0)
        found.append({"path": path, "source": source, "head": head, "text": text, "old": bool(old), "place": (place + down, down)})
    return sorted(found, key=lambda r: r["place"])[:k]


def show(r):
    mark = " ⚠ заменено" if r["old"] else ""
    return f"[{r['source']}]{mark} {r['path']} :: {r['head']}\n{r['text']}\n"


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("query", help='вопрос или слово "index"')
    a.add_argument("-k", type=int, default=5, help="сколько показать")
    a.add_argument("--mode", choices=["words", "sense", "both"], default="both")
    a = a.parse_args()
    cfg = load_config()
    if a.query == "index":
        try:
            changed, gone, total = index(cfg)
        except OSError as e:
            sys.exit(f"не вышло: {e}")
        print(f"обновил файлов: {changed}, убрал: {gone}, всего кусков: {total}")
        return
    try:
        index(cfg, limit=30)
    except OSError as e:
        print(f"индекс не обновился: {e}", file=sys.stderr)
    for r in search(cfg, a.query, a.k, a.mode):
        print(show(r))


if __name__ == "__main__":
    main()
