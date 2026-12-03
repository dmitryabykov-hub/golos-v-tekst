#!/opt/recorder/venv/bin/python
"""Пополнение библиотеки голосов.
  voice_add.py <аудио>                           голоса в файле и сходство с библиотекой
  voice_add.py <аудио> <ключ> best               добавить образец <ключ>: голос, больше всех похожий на <ключ>
  voice_add.py <аудио> <ключ> <N> ["Имя"]        добавить образец <ключ> из голоса N (порядок появления)
Образец пишется в /opt/recorder/voice/<ключ>_<время>.npy; имя — в voice/names.json."""
import os, sys, json, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/opt/recorder")
import numpy as np
import enroll
from recorder import voice_library, VOICE_DIR


def main():
    a = sys.argv[1:]
    if not a:
        print(__doc__); return
    sp = enroll.speakers(a[0])
    lib = voice_library()
    vecs = []
    for i, (spk, f, t, e) in enumerate(sp, 1):
        e = np.asarray(e, dtype="float32"); e /= np.linalg.norm(e)
        vecs.append(e)
        sims = ", ".join(f"{k} {max(float(v @ e) for v in vs):.2f}" for k, (_, vs) in lib.items())
        print(f"голос {i}: с {int(f // 60):02d}:{int(f % 60):02d}, говорит {t:.0f} с | {sims}")
    if len(a) < 3:
        return
    key = a[1]
    if a[2] == "best":
        if key not in lib:
            raise SystemExit(f"нет образцов {key} для выбора best")
        idx = max(range(len(vecs)), key=lambda i: max(float(v @ vecs[i]) for v in lib[key][1]))
    else:
        idx = int(a[2]) - 1
    out = os.path.join(VOICE_DIR, f"{key}_{time.strftime('%Y%m%d%H%M%S')}.npy")
    np.save(out, vecs[idx])
    if len(a) > 3:
        p = os.path.join(VOICE_DIR, "names.json")
        names = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}
        names[key] = a[3]
        json.dump(names, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"добавлен голос {idx + 1} как {key}: {out}")


if __name__ == "__main__":
    main()
