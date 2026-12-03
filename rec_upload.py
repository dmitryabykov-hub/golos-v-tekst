#!/usr/bin/env python3
"""Прием записей с iPhone (Webhook Audio Recorder) -> Nextcloud Записи/Входящие.
Слушает 127.0.0.1:8090, наружу через Caddy: https://<ваш-домен>/<путь-приема>
Ключ: REC_UPLOAD_TOKEN в /etc/recorder.env (заголовок Authorization: Bearer <ключ> или X-Token, или ?token=).
Принимает multipart/form-data (любое файловое поле) или сырое тело. Пишет .part, потом переименовывает."""
import os, re, sys, time, hmac, cgi, shutil, datetime, subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

DEST = "/var/snap/nextcloud/common/nextcloud/data/<user>/files/Записи/Входящие"
MAXB = 2 * 1024 ** 3
EXT = {"audio/mp4": ".m4a", "audio/x-m4a": ".m4a", "audio/m4a": ".m4a", "audio/mpeg": ".mp3", "audio/mp3": ".mp3",
       "audio/wav": ".wav", "audio/x-wav": ".wav", "audio/aac": ".aac", "audio/ogg": ".ogg", "audio/webm": ".webm",
       "audio/x-caf": ".caf", "video/mp4": ".m4a"}


def token():
    for l in open("/etc/recorder.env", encoding="utf-8"):
        if l.startswith("REC_UPLOAD_TOKEN="):
            return l.split("=", 1)[1].strip()
    return ""


def safe(n):
    n = os.path.basename(n or "").strip()
    n = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", n)
    return n[:120]


def place(tmp, name):
    os.makedirs(DEST, exist_ok=True)
    b, e = os.path.splitext(name)
    dst = os.path.join(DEST, name)
    i = 2
    while os.path.exists(dst):
        dst = os.path.join(DEST, f"{b} ({i}){e}")
        i += 1
    os.rename(tmp, dst)
    subprocess.Popen(["nextcloud.occ", "files:scan", "--path=<user>/files/Записи/Входящие", "-q"])
    return dst


def start_stamp(path, stem):
    """Время начала записи для имени файла. Диктофон iPhone при отправке теряет дату записи, поэтому:
    1) дата в названии (12.11, 26-11-2026, 16.11.26) -> эта дата, 00-00-00 (время неизвестно, календарь не сопоставляется);
    2) иначе отправка сразу после встречи: начало = сейчас - длительность."""
    now = datetime.datetime.now()
    m = re.search(r"(?<!\d)(\d{1,2})[.\-/](\d{1,2})(?:[.\-/](\d{2,4}))?(?!\d)", stem or "")
    if m:
        d, mo, y = int(m.group(1)), int(m.group(2)), m.group(3)
        y = int(y) + (2000 if y and len(y) == 2 else 0) if y else now.year
        try:
            t = datetime.datetime(y, mo, d)
            if t > now:
                t = t.replace(year=y - 1)
            return t.strftime("%Y-%m-%d 00-00-00")
        except ValueError:
            pass
    try:
        r = subprocess.run(["ffprobe", "-v", "quiet", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                           capture_output=True, text=True, timeout=30)
        dur = float(r.stdout.strip())
        return (now - datetime.timedelta(seconds=dur)).strftime("%Y-%m-%d %H-%M-%S")
    except Exception:
        return None


class H(BaseHTTPRequestHandler):
    def log_message(self, f, *a):
        sys.stderr.write("%s %s\n" % (self.headers.get("X-Forwarded-For", self.client_address[0]), f % a))

    def reply(self, code, text):
        b = text.encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def authed(self):
        t = token()
        q = parse_qs(urlparse(self.path).query)
        got = (self.headers.get("Authorization", "").removeprefix("Bearer ").strip()
               or self.headers.get("X-Token", "").strip() or (q.get("token") or [""])[0])
        return bool(t) and hmac.compare_digest(got, t)

    def do_GET(self):
        self.reply(200 if self.authed() else 401, '{"ok":%s}' % ("true" if self.authed() else "false"))

    def do_POST(self):
        if not self.authed():
            return self.reply(401, '{"error":"unauthorized"}')
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0 or n > MAXB:
            return self.reply(413 if n else 411, '{"error":"bad length"}')
        stamp = datetime.datetime.now().strftime("%Y-%m-%d %H-%M-%S")
        tmp = os.path.join(DEST, f".upload-{os.getpid()}-{time.time_ns()}.part")
        os.makedirs(DEST, exist_ok=True)
        ctype = self.headers.get("Content-Type", "")
        name = None
        if ctype.startswith("multipart/form-data"):
            fs = cgi.FieldStorage(fp=self.rfile, headers=self.headers,
                                  environ={"REQUEST_METHOD": "POST", "CONTENT_TYPE": ctype, "CONTENT_LENGTH": str(n)})
            item = None
            for k in fs.keys():
                v = fs[k]
                v = v[0] if isinstance(v, list) else v
                if getattr(v, "filename", None):
                    item = v
                    break
            if item is None:
                return self.reply(400, '{"error":"no file field"}')
            with open(tmp, "wb") as o:
                shutil.copyfileobj(item.file, o)
            name = safe(item.filename)
            ext = os.path.splitext(name)[1] or EXT.get((item.type or "").split(";")[0], ".m4a")
        else:
            left = n
            with open(tmp, "wb") as o:
                while left:
                    c = self.rfile.read(min(1 << 20, left))
                    if not c:
                        break
                    o.write(c)
                    left -= len(c)
            if left:
                os.remove(tmp)
                return self.reply(400, '{"error":"incomplete"}')
            name = safe(self.headers.get("X-Filename", ""))
            ext = os.path.splitext(name)[1] or EXT.get(ctype.split(";")[0], ".m4a")
        if os.path.getsize(tmp) < 1000:
            os.remove(tmp)
            return self.reply(400, '{"error":"too small"}')
        stem = os.path.splitext(name)[0] if name else ""
        stamp = start_stamp(tmp, stem) or stamp
        dst = place(tmp, f"{stamp} {stem}".strip() + ext)
        self.log_message("saved %s (%d bytes)", os.path.basename(dst), os.path.getsize(dst))
        self.reply(200, '{"ok":true}')


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 8090), H).serve_forever()
