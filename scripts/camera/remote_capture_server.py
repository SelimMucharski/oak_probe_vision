#!/usr/bin/env python3
import argparse
import json
import platform
import secrets
import shutil
import signal
import socket
import subprocess
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import depthai as dai

DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / "data" / "oak_recordings"

SOCKETS = {
    "left": dai.CameraBoardSocket.CAM_B,
    "right": dai.CameraBoardSocket.CAM_C,
}


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]


def local_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


class Recorder:
    def __init__(self, name: str, fps: float):
        self.name = name
        self.fps = fps
        self.path = None
        self.writer = None
        self.frames = 0

    @property
    def active(self) -> bool:
        return self.path is not None

    def start(self, directory: Path):
        self.path = directory / f"{self.name}_{timestamp()}.mp4"
        self.frames = 0

    def write(self, frame):
        if not self.active:
            return
        if self.writer is None:
            h, w = frame.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self.writer = cv2.VideoWriter(str(self.path), fourcc, self.fps, (w, h))
            if not self.writer.isOpened():
                raise RuntimeError(f"Nie można otworzyć pliku wideo: {self.path}")
        self.writer.write(frame)
        self.frames += 1

    def stop(self):
        saved = None
        if self.writer is not None:
            self.writer.release()
            saved = self.path
            print(f"[REC] Zapisano {self.path} ({self.frames} klatek)")
        self.writer = None
        self.path = None
        return saved


class CaptureState:
    def __init__(self, names, args, photo_dir: Path, video_dir: Path):
        self.names = names
        self.photo_dir = photo_dir
        self.video_dir = video_dir
        self.photo_format = args.photo_format
        self.output_root = Path(args.output)

        self.lock = threading.Lock()
        self.latest = {}
        self.recorders = {n: Recorder(n, args.fps) for n in names}
        self.rec_started = None
        self.last_photo_path = None
        self.last_thumb = None
        self.last_video = None
        self.camera_ok = False
        self.stop_event = threading.Event()

        self.jpeg = {}
        self.jpeg_seq = 0
        self.jpeg_cond = threading.Condition()
        self.viewers = 0
        self.viewers_lock = threading.Lock()

    def on_frame(self, name, frame):
        with self.lock:
            self.latest[name] = frame
            self.recorders[name].write(frame)

    def publish_preview(self, name, jpg: bytes):
        with self.jpeg_cond:
            self.jpeg[name] = jpg
            self.jpeg_seq += 1
            self.jpeg_cond.notify_all()

    def add_viewer(self, delta: int):
        with self.viewers_lock:
            self.viewers += delta

    @property
    def recording(self) -> bool:
        return self.rec_started is not None

    def take_photo(self):
        with self.lock:
            if not self.camera_ok or len(self.latest) < len(self.names):
                raise RuntimeError("Brak obrazu z kamery")
            frames = dict(self.latest)
        ts = timestamp()
        saved = []
        for name, frame in frames.items():
            path = self.photo_dir / f"{name}_{ts}.{self.photo_format}"
            if not cv2.imwrite(str(path), frame):
                raise RuntimeError(f"Nie udało się zapisać {path}")
            print(f"[FOTO] Zapisano {path}")
            saved.append(path)
        self.last_photo_path = saved[0]
        thumb = frames[self.names[0]]
        h, w = thumb.shape[:2]
        if w > 480:
            thumb = cv2.resize(thumb, (480, int(h * 480 / w)))
        ok, buf = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 80])
        self.last_thumb = buf.tobytes() if ok else None
        return [p.name for p in saved]

    def set_recording(self, on: bool):
        with self.lock:
            files = []
            if on and not self.recording:
                if not self.camera_ok:
                    raise RuntimeError("Brak obrazu z kamery")
                for r in self.recorders.values():
                    r.start(self.video_dir)
                self.rec_started = time.time()
                print("[REC] Nagrywanie rozpoczęte")
            elif not on and self.recording:
                for r in self.recorders.values():
                    p = r.stop()
                    if p:
                        files.append(p.name)
                self.rec_started = None
                if files:
                    self.last_video = files[0]
            return {"recording": self.recording, "files": files}

    def status(self):
        try:
            free_gb = shutil.disk_usage(self.output_root).free / 1e9
        except OSError:
            free_gb = -1.0
        return {
            "cameras": self.names,
            "camera_ok": self.camera_ok,
            "recording": self.recording,
            "elapsed": (time.time() - self.rec_started) if self.recording else 0,
            "last_photo": self.last_photo_path.name if self.last_photo_path else None,
            "last_video": self.last_video,
            "free_gb": free_gb,
        }


def run_camera(state: CaptureState, args):
    with dai.Pipeline() as pipeline:
        queues = {}
        for name in state.names:
            cam = pipeline.create(dai.node.Camera).build(SOCKETS[name])
            out = cam.requestOutput(
                (args.width, args.height),
                type=dai.ImgFrame.Type.BGR888i,
                fps=args.fps,
            )
            queues[name] = out.createOutputQueue(maxSize=4, blocking=False)

        pipeline.start()
        state.camera_ok = True
        print(f"[KAMERA] Połączono: {', '.join(state.names)} | "
              f"{args.width}x{args.height} @ {args.fps} FPS")

        interval = 1.0 / args.preview_fps
        last_preview = 0.0
        while pipeline.isRunning() and not state.stop_event.is_set():
            got = False
            for name, q in queues.items():
                msg = q.tryGet()
                if msg is not None:
                    state.on_frame(name, msg.getCvFrame())
                    got = True

            now = time.monotonic()
            if state.viewers > 0 and now - last_preview >= interval:
                last_preview = now
                for name in state.names:
                    frame = state.latest.get(name)
                    if frame is None:
                        continue
                    h, w = frame.shape[:2]
                    if w > args.preview_width:
                        frame = cv2.resize(frame, (args.preview_width,
                                                   int(h * args.preview_width / w)))
                    ok, buf = cv2.imencode(".jpg", frame,
                                           [cv2.IMWRITE_JPEG_QUALITY, args.preview_quality])
                    if ok:
                        state.publish_preview(name, buf.tobytes())

            if not got:
                time.sleep(0.003)


def camera_loop(state: CaptureState, args):
    while not state.stop_event.is_set():
        try:
            run_camera(state, args)
        except Exception as e:
            print(f"[KAMERA] Błąd: {e}")
        finally:
            state.camera_ok = False
        if state.recording:
            print("[REC] Kamera rozłączona - zamykam nagranie")
            state.set_recording(False)
        if not state.stop_event.is_set():
            print("[KAMERA] Ponowna próba połączenia za 3 s...")
            state.stop_event.wait(3)


class SleepInhibitor:
    def __init__(self):
        self.proc = None
        self.system = platform.system()

    def start(self):
        if self.system == "Linux":
            if shutil.which("systemd-inhibit"):
                def die_with_parent():
                    try:
                        import ctypes
                        ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM)
                    except Exception:
                        pass

                self.proc = subprocess.Popen(
                    ["systemd-inhibit",
                     "--what=handle-lid-switch:sleep:idle",
                     "--who=oak_remote_capture",
                     "--why=Nagrywanie z kamery OAK-D SR",
                     "--mode=block", "sleep", "infinity"],
                    preexec_fn=die_with_parent,
                )
                time.sleep(0.3)
                if self.proc.poll() is None:
                    print("[ZASILANIE] Zamknięcie klapy i usypianie zablokowane (systemd-inhibit)")
                else:
                    print("[ZASILANIE] UWAGA: systemd-inhibit nie zadziałał. Ustaw "
                          "HandleLidSwitch=ignore w /etc/systemd/logind.conf")
                    self.proc = None
            else:
                print("[ZASILANIE] UWAGA: brak systemd-inhibit. Ustaw "
                      "HandleLidSwitch=ignore w /etc/systemd/logind.conf")

        elif self.system == "Windows":
            import ctypes
            ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
            ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
            print("[ZASILANIE] Usypianie z bezczynności zablokowane.\n"
                  "  Aby działało po zamknięciu klapy (na zasilaczu), uruchom raz jako admin:\n"
                  "    powercfg /setacvalueindex SCHEME_CURRENT SUB_BUTTONS LIDACTION 0\n"
                  "    powercfg /setactive SCHEME_CURRENT\n"
                  "  (przywrócenie usypiania: LIDACTION 1)")

        elif self.system == "Darwin":
            self.proc = subprocess.Popen(["caffeinate", "-ims"])
            print("[ZASILANIE] Usypianie z bezczynności zablokowane (caffeinate).\n"
                  "  Do pracy z zamkniętą klapą: sudo pmset -a disablesleep 1\n"
                  "  (przywrócenie: sudo pmset -a disablesleep 0)")

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
        if self.system == "Windows":
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


INDEX_HTML = """<!doctype html>
<html lang="pl"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>OAK-D SR</title>
<style>
:root{color-scheme:dark}
body{margin:0;font-family:system-ui,-apple-system,sans-serif;background:#111;color:#eee;
     padding:12px 12px calc(110px + env(safe-area-inset-bottom))}
h1{font-size:18px;margin:4px 0 10px;display:flex;align-items:center;gap:8px}
.cams{display:grid;gap:8px;grid-template-columns:repeat(auto-fit,minmax(280px,1fr))}
.cam{position:relative}
.cam img{width:100%;aspect-ratio:16/10;object-fit:contain;border-radius:8px;background:#000;display:block}
.cam span{position:absolute;left:8px;top:6px;background:#0009;padding:2px 8px;border-radius:4px;font-size:13px}
#recbadge{display:none;position:fixed;top:12px;right:12px;background:#d33;color:#fff;
          padding:4px 10px;border-radius:14px;font-weight:600;font-size:14px}
#status{margin:10px 0;font-size:14px;color:#aaa;line-height:1.4}
#last{max-width:220px;width:45%;border-radius:6px;display:none;margin-top:6px}
.bar{position:fixed;left:0;right:0;bottom:0;display:flex;gap:10px;background:#1b1b1b;
     border-top:1px solid #333;padding:12px 12px calc(12px + env(safe-area-inset-bottom))}
button{flex:1;font-size:20px;padding:18px 8px;border:0;border-radius:14px;color:#fff;
       background:#2d6cdf;font-weight:600}
button:active{filter:brightness(1.3)}
#rec{background:#444}
#rec.on{background:#d33}
#toast{position:fixed;left:50%;bottom:120px;transform:translateX(-50%);background:#333;
       color:#fff;padding:10px 16px;border-radius:10px;font-size:14px;opacity:0;
       transition:opacity .2s;pointer-events:none;max-width:90vw;text-align:center}
#toast.show{opacity:1}
</style></head><body>
<h1>OAK-D SR</h1>
<div id="recbadge">● REC</div>
<div class="cams" id="cams"></div>
<div id="status">Łączenie…</div>
<img id="last" alt="ostatnie zdjęcie">
<div class="bar">
  <button id="photo">📸 Zdjęcie</button>
  <button id="rec">⏺ Nagrywaj</button>
</div>
<div id="toast"></div>
<script>
const token = new URLSearchParams(location.search).get('token') || '';
const q = token ? ('?token=' + encodeURIComponent(token)) : '';
const withQ = (p, extra) => p + (q ? q + (extra ? '&' + extra : '') : (extra ? '?' + extra : ''));
let built = false;

function fmt(s){s=Math.floor(s);return String(Math.floor(s/60)).padStart(2,'0')+':'+String(s%60).padStart(2,'0');}
function toast(t){const e=document.getElementById('toast');e.textContent=t;e.classList.add('show');
  clearTimeout(e._t);e._t=setTimeout(()=>e.classList.remove('show'),2500);}
async function api(path, method='GET'){
  const r = await fetch(withQ(path), {method});
  if(!r.ok) throw new Error((await r.text()) || r.status);
  return r.json();
}
function build(cams){
  const c=document.getElementById('cams'); c.innerHTML='';
  for(const n of cams){
    const d=document.createElement('div'); d.className='cam';
    const i=document.createElement('img'); i.src=withQ('/stream/'+n, 't='+Date.now());
    const s=document.createElement('span'); s.textContent=n;
    d.append(i,s); c.append(d);
  }
  built=true;
}
async function refresh(){
  try{
    const s=await api('/api/status');
    if(!built) build(s.cameras);
    const b=document.getElementById('rec');
    b.classList.toggle('on', s.recording);
    b.textContent = s.recording ? '⏹ Stop ' + fmt(s.elapsed) : '⏺ Nagrywaj';
    document.getElementById('recbadge').style.display = s.recording ? 'block' : 'none';
    let t = (s.camera_ok ? 'Kamera OK' : '⚠️ Kamera niedostępna') +
            ' · wolne: ' + s.free_gb.toFixed(1) + ' GB';
    if(s.last_photo) t += '<br>Ostatnie zdjęcie: ' + s.last_photo;
    if(s.last_video) t += '<br>Ostatnie nagranie: ' + s.last_video;
    document.getElementById('status').innerHTML = t;
  }catch(e){
    document.getElementById('status').textContent = 'Brak połączenia z serwerem';
  }
}
document.getElementById('photo').onclick = async () => {
  try{
    const r = await api('/api/photo', 'POST');
    toast('Zapisano: ' + r.files.join(', '));
    const l=document.getElementById('last');
    l.src = withQ('/api/last_photo', 't='+Date.now()); l.style.display='block';
    if(navigator.vibrate) navigator.vibrate(50);
  }catch(e){ toast('Błąd: ' + e.message); }
};
document.getElementById('rec').onclick = async () => {
  try{
    const r = await api('/api/record/toggle', 'POST');
    toast(r.recording ? 'Nagrywanie rozpoczęte' : 'Zapisano: ' + r.files.join(', '));
    if(navigator.vibrate) navigator.vibrate(r.recording ? [50,50,50] : 100);
    refresh();
  }catch(e){ toast('Błąd: ' + e.message); }
};
document.addEventListener('visibilitychange', () => { if(!document.hidden){ built=false; refresh(); } });
refresh(); setInterval(refresh, 1000);
</script></body></html>
"""


CLIENT_GONE = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError)


class QuietHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        import sys
        if isinstance(sys.exc_info()[1], CLIENT_GONE):
            return
        super().handle_error(request, client_address)


def make_handler(state: CaptureState, token):
    class Handler(BaseHTTPRequestHandler):
        server_version = "OAKCapture/2.0"

        def log_message(self, fmt, *args):
            pass

        def _send(self, code, body: bytes, ctype="text/plain; charset=utf-8"):
            try:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            except CLIENT_GONE:
                pass

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj).encode("utf-8"), "application/json")

        def _error(self, code, msg):
            self._send(code, msg.encode("utf-8"))

        def _auth(self, query) -> bool:
            if not token:
                return True
            given = query.get("token", [None])[0] or self.headers.get("X-Token")
            if given == token:
                return True
            self._error(403, "Brak dostępu (zły token)")
            return False

        def do_GET(self):
            url = urlparse(self.path)
            if not self._auth(parse_qs(url.query)):
                return
            path = url.path
            if path == "/":
                self._send(200, INDEX_HTML.encode("utf-8"), "text/html; charset=utf-8")
            elif path == "/api/status":
                self._json(state.status())
            elif path.startswith("/stream/"):
                name = path.rsplit("/", 1)[-1]
                if name in state.names:
                    self._stream(name)
                else:
                    self._error(404, "Nieznana kamera")
            elif path == "/api/last_photo":
                if state.last_thumb:
                    self._send(200, state.last_thumb, "image/jpeg")
                else:
                    self._error(404, "Brak zdjęć")
            elif path == "/favicon.ico":
                self._send(204, b"")
            else:
                self._error(404, "Nie znaleziono")

        def do_POST(self):
            url = urlparse(self.path)
            if not self._auth(parse_qs(url.query)):
                return
            try:
                if url.path == "/api/photo":
                    self._json({"files": state.take_photo()})
                elif url.path == "/api/record/toggle":
                    self._json(state.set_recording(not state.recording))
                elif url.path == "/api/record/start":
                    self._json(state.set_recording(True))
                elif url.path == "/api/record/stop":
                    self._json(state.set_recording(False))
                else:
                    self._error(404, "Nie znaleziono")
            except RuntimeError as e:
                self._error(503, str(e))

        def _stream(self, name):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-cache, private")
            self.send_header("Pragma", "no-cache")
            self.end_headers()
            state.add_viewer(1)
            last_seq = -1
            try:
                while not state.stop_event.is_set():
                    with state.jpeg_cond:
                        state.jpeg_cond.wait_for(
                            lambda: state.jpeg_seq != last_seq or state.stop_event.is_set(),
                            timeout=2.0)
                        last_seq = state.jpeg_seq
                        jpg = state.jpeg.get(name)
                    if jpg is None:
                        continue
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n"
                                     b"Content-Length: %d\r\n\r\n" % len(jpg))
                    self.wfile.write(jpg)
                    self.wfile.write(b"\r\n")
            except CLIENT_GONE:
                pass
            finally:
                state.add_viewer(-1)

    return Handler


def parse_args():
    p = argparse.ArgumentParser(description="OAK-D SR: nagrywanie i zdjęcia sterowane z telefonu")
    p.add_argument("-o", "--output", default=str(DEFAULT_OUTPUT),
                   help="Katalog główny zapisu (domyślnie: <projekt>/data/oak_recordings)")
    p.add_argument("-c", "--camera", choices=["left", "right", "both"], default="left",
                   help="Która kamera (domyślnie: left)")
    p.add_argument("--width", type=int, default=1280, help="Szerokość obrazu")
    p.add_argument("--height", type=int, default=800, help="Wysokość obrazu")
    p.add_argument("--fps", type=float, default=30.0, help="Klatki na sekundę")
    p.add_argument("--photo-format", choices=["png", "jpg"], default="png",
                   help="Format zdjęć (domyślnie: png, bezstratny)")
    p.add_argument("--host", default="0.0.0.0", help="Adres serwera (domyślnie: wszystkie)")
    p.add_argument("--port", type=int, default=8080, help="Port serwera (domyślnie: 8080)")
    p.add_argument("--token", default=None,
                   help="Hasło dostępu do panelu; 'auto' generuje losowe")
    p.add_argument("--preview-fps", type=float, default=15.0, help="FPS podglądu w przeglądarce")
    p.add_argument("--preview-width", type=int, default=640, help="Szerokość podglądu")
    p.add_argument("--preview-quality", type=int, default=70, help="Jakość JPEG podglądu")
    p.add_argument("--allow-sleep", action="store_true",
                   help="Nie blokuj usypiania / zamknięcia klapy")
    return p.parse_args()


def main():
    args = parse_args()
    if args.token == "auto":
        args.token = secrets.token_urlsafe(6)
    names = ["left", "right"] if args.camera == "both" else [args.camera]

    session_dir = Path(args.output) / datetime.now().strftime("%Y-%m-%d")
    photo_dir = session_dir / "photos"
    video_dir = session_dir / "videos"
    photo_dir.mkdir(parents=True, exist_ok=True)
    video_dir.mkdir(parents=True, exist_ok=True)

    state = CaptureState(names, args, photo_dir, video_dir)

    inhibitor = SleepInhibitor()
    if not args.allow_sleep:
        inhibitor.start()

    server = QuietHTTPServer((args.host, args.port), make_handler(state, args.token))
    threading.Thread(target=server.serve_forever, daemon=True).start()

    url = f"http://{local_ip()}:{args.port}/" + (f"?token={args.token}" if args.token else "")
    print(f"Zapis do: {session_dir.resolve()}")
    print(f"Panel na telefonie: {url}")
    print("Zatrzymanie: Ctrl+C")

    def handle_signal(*_):
        state.stop_event.set()

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    try:
        camera_loop(state, args)
    finally:
        print("\nZamykanie...")
        state.set_recording(False)
        with state.jpeg_cond:
            state.jpeg_cond.notify_all()
        server.shutdown()
        inhibitor.stop()


if __name__ == "__main__":
    main()
