#!/usr/bin/env python3
"""Кто был «Спикер N» в записи: пополняет библиотеку голосов и подписывает заметки.
  who.py recent [N]                          последние записи с неопознанными голосами (JSON)
  who.py speakers <hash>                     голоса записи (JSON)
  who.py people                              список людей (JSON)
  who.py apply <hash> "<Спикер N>" <ключ>    сохранить голос как <ключ>, заменить «Спикер N» на имя в расшифровке и мемо
Только для рабочих записей. Ничего не удаляет; перед правкой заметок кладет копию *.bak-who."""
import os, sys, json, time, glob, shutil

EMB = "/opt/recorder/emb"
VOICE = "/opt/recorder/voice"
PEOPLE = {  # ключ -> имя (как в заметках); ключ = префикс файлов voice/<ключ>_*.npy
    "owner": "Владелец",
}


def people():
    p = dict(PEOPLE)
    try:
        p.update(json.load(open(os.path.join(VOICE, "names.json"), encoding="utf-8")))
    except Exception:
        pass
    return p


def load(h):
    if not h.isalnum():
        raise SystemExit("bad id")
    return json.load(open(os.path.join(EMB, h + ".json"), encoding="utf-8"))


def recent(n=8):
    rows = []
    for f in sorted(glob.glob(os.path.join(EMB, "*.json")), key=os.path.getmtime, reverse=True):
        j = json.load(open(f, encoding="utf-8"))
        unk = [s for s in j.get("speakers", {}) if s.startswith("Спикер")]
        if j.get("work") and unk:
            rows.append({"id": os.path.basename(f)[:-5], "title": f"{j['day'][5:]} {j['hm'].replace('-', ':')} {j['title']}"[:60],
                         "unknown": len(unk)})
        if len(rows) >= n:
            break
    return rows


def speakers(h):
    j = load(h)
    return [{"name": s, "talk": v.get("talk", 0), "sample": j.get("samples", {}).get(s, "")}
            for s, v in sorted(j["speakers"].items(), key=lambda x: -x[1].get("talk", 0))]


def apply(h, spk, key):
    j = load(h)
    if spk not in j["speakers"]:
        raise SystemExit(f"нет голоса {spk}")
    name = people().get(key)
    if not name:
        raise SystemExit(f"неизвестный ключ {key}")
    if name in j["speakers"]:
        raise SystemExit(f"{name} уже есть в этой записи отдельным голосом, {spk} кто-то другой")
    import struct
    vec = j["speakers"][spk]["vec"]
    # .npy без numpy: заголовок формата 1.0, float32 little-endian
    hdr = "{'descr': '<f4', 'fortran_order': False, 'shape': (%d,), }" % len(vec)
    hdr += " " * (64 - (10 + len(hdr) + 1) % 64) + "\n"
    out = os.path.join(VOICE, f"{key}_{time.strftime('%Y%m%d%H%M%S')}.npy")
    with open(out, "wb") as f:
        f.write(b"\x93NUMPY\x01\x00" + struct.pack("<H", len(hdr)) + hdr.encode("latin1"))
        f.write(struct.pack(f"<{len(vec)}f", *vec))
    names = {}
    p = os.path.join(VOICE, "names.json")
    if os.path.exists(p):
        names = json.load(open(p, encoding="utf-8"))
    if names.get(key) != name:
        names[key] = name
        json.dump(names, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    fixed = []
    for path in (j.get("transcript"), j.get("memo")):
        if path and os.path.exists(path):
            t = open(path, encoding="utf-8").read()
            t2 = t.replace(f"] {spk}:**", f"] {name}:**") if path == j.get("transcript") else t
            t2 = t2.replace(f"{spk} ", f"{name} ").replace(f"{spk}:", f"{name}:").replace(f"{spk})", f"{name})") \
                .replace(f"{spk},", f"{name},").replace(f"{spk}\n", f"{name}\n") if path == j.get("memo") else t2
            if t2 != t:
                shutil.copy2(path, path + ".bak-who")
                open(path, "w", encoding="utf-8").write(t2)
                fixed.append(os.path.basename(path))
    j["speakers"][name] = j["speakers"].pop(spk)
    if spk in j.get("samples", {}):
        j["samples"][name] = j["samples"].pop(spk)
    json.dump(j, open(os.path.join(EMB, h + ".json"), "w", encoding="utf-8"), ensure_ascii=False)
    return (f"Готово: {spk} → {name}. Голос сохранен, со следующих записей подписывается сам."
            + (f"\nИсправлено: {', '.join(fixed)}" if fixed else ""))


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a:
        print(__doc__)
    elif a[0] == "recent":
        print(json.dumps(recent(int(a[1]) if len(a) > 1 else 8), ensure_ascii=False))
    elif a[0] == "speakers":
        print(json.dumps(speakers(a[1]), ensure_ascii=False))
    elif a[0] == "people":
        print(json.dumps(people(), ensure_ascii=False))
    elif a[0] == "apply" and len(a) == 4:
        print(apply(a[1], a[2], a[3]))
    else:
        print(__doc__)
