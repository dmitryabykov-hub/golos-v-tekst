#!/opt/recorder/venv/bin/python
"""Образец голоса владельца для автоподписи «Владелец» в расшифровках.
  enroll.py <аудио>            показать голоса в файле (порядок появления, время речи)
  enroll.py <аудио> <N> [add]  сохранить голос N (1 = первый появившийся) как голос владельца;
                               add = усреднить с уже сохраненным образцом
Образец: /opt/recorder/voice/owner.npy (вектор голоса, не аудио)."""
import os, sys, subprocess, tempfile, warnings
warnings.filterwarnings("ignore")
import numpy as np

VOICE = "/opt/recorder/voice/owner.npy"


def env(key):
    for l in open("/etc/recorder.env", encoding="utf-8"):
        if l.startswith(key + "="):
            return l.split("=", 1)[1].strip()
    return ""


def speakers(path):
    import torch, soundfile as sf
    from pyannote.audio import Pipeline
    torch.set_num_threads(3)
    with tempfile.TemporaryDirectory(dir="/opt/recorder/work") as td:
        wav = os.path.join(td, "e.wav")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", path, "-ac", "1", "-ar", "16000", wav], check=True)
        w, sr = sf.read(wav, dtype="float32")
    p = Pipeline.from_pretrained("pyannote/speaker-diarization-community-1", token=env("HF_TOKEN"))
    d = p({"waveform": torch.from_numpy(w).unsqueeze(0), "sample_rate": sr})
    labels = d.speaker_diarization.labels()
    first, talk = {}, {}
    for s, _, spk in d.exclusive_speaker_diarization.itertracks(yield_label=True):
        first.setdefault(spk, s.start)
        talk[spk] = talk.get(spk, 0) + s.duration
    order = sorted(first, key=first.get)
    return [(spk, first[spk], talk[spk], d.speaker_embeddings[labels.index(spk)]) for spk in order]


def main():
    a = sys.argv[1:]
    if not a:
        print(__doc__); return
    sp = speakers(a[0])
    for i, (spk, f, t, _) in enumerate(sp, 1):
        print(f"голос {i}: впервые на {int(f//60):02d}:{int(f%60):02d}, говорит {t:.0f} с")
    if len(a) >= 2:
        v = np.asarray(sp[int(a[1]) - 1][3], dtype="float32")
        v /= np.linalg.norm(v)
        if len(a) >= 3 and a[2] == "add" and os.path.exists(VOICE):
            v = np.load(VOICE) + v
            v /= np.linalg.norm(v)
        os.makedirs(os.path.dirname(VOICE), exist_ok=True)
        np.save(VOICE, v)
        print("сохранено:", VOICE)


if __name__ == "__main__":
    main()
