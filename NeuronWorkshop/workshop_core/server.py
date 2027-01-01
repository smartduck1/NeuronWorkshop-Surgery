"""Single-user Workshop console. Loopback only, no remote assets and no shell endpoint."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import hmac
import os
from pathlib import Path
import secrets
import subprocess
import sys
import threading
import webbrowser

from .common import canonical,loads,require
from .studio import Studio

ASSETS=Path(__file__).parent/"ui"
CONTENT={"/":("index.html","text/html; charset=utf-8"),
         "/index.html":("index.html","text/html; charset=utf-8"),
         "/workshop.css":("workshop.css","text/css; charset=utf-8"),
         "/trace.js":("trace.js","application/javascript; charset=utf-8"),
         "/trace.css":("trace.css","text/css; charset=utf-8"),
         "/workshop.js":("workshop.js","application/javascript; charset=utf-8"),
         "/library.js":("library.js","application/javascript; charset=utf-8"),
         "/mark.svg":("mark.svg","image/svg+xml")}


class LocalServer(ThreadingHTTPServer):
    """A new random capability per process. No API responses are cached."""
    daemon_threads=False
    allow_reuse_address=False

    def __init__(self,studio,*,port=0):
        self.studio=studio
        self.capability=secrets.token_hex(32)
        super().__init__(("127.0.0.1",port),Handler)
        self.local_host=f"127.0.0.1:{self.server_port}"
        self.origin="http://"+self.local_host
        self.url=self.origin+"/#session="+self.capability


class Handler(BaseHTTPRequestHandler):
    server_version="Workshop"
    sys_version=""

    def log_message(self,*args):pass

    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    def _headers(self,status,kind,size):
        self.send_response(status)
        self.send_header("Content-Type",kind)
        self.send_header("Content-Length",str(size))
        self.send_header("Cache-Control","no-store")
        self.send_header("Referrer-Policy","no-referrer")
        self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Cross-Origin-Resource-Policy","same-origin")
        self.send_header("X-Frame-Options","DENY")
        self.send_header("Permissions-Policy","camera=(), microphone=(), geolocation=()")
        self.send_header("Content-Security-Policy","default-src 'none'; script-src 'self'; "
                         "style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
                         "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        self.end_headers()

    def _send(self,status,payload):
        data=canonical(payload)
        self._headers(status,"application/json; charset=utf-8",len(data))
        try:self.wfile.write(data)
        except (ConnectionError,TimeoutError):pass

    def _host(self):
        return self.headers.get_all("Host",[])==[self.server.local_host]and self.client_address[0]=="127.0.0.1"

    def do_GET(self):
        if not self._host():
            return self._send(403,dict(error="Local host only"))
        if self.path not in CONTENT:
            return self._send(404,dict(error="No such page"))
        key,kind=CONTENT[self.path]
        p=ASSETS/key
        if not p.is_file() or p.is_symlink():
            return self._send(404,dict(error="Missing static asset"))
        data=p.read_bytes()
        self._headers(200,kind,len(data))
        try:self.wfile.write(data)
        except (ConnectionError,TimeoutError):pass

    def do_POST(self):
        if not self._host() or self.path!="/api" or self.headers.get_all("Origin",[])!=[self.server.origin]:
            return self._send(403,dict(error="Use the Workshop tab opened by the launcher"))
        token=self.headers.get("X-Workshop-Session","")
        if not token.isascii() or not hmac.compare_digest(token,self.server.capability):
            return self._send(403,dict(error="Restart Workshop or use the link printed by your launcher"))
        try:
            lengths=self.headers.get_all("Content-Length",[])
            require(len(lengths)==1 and lengths[0].isdigit()and "Transfer-Encoding"not in self.headers,
                    "A single content length is required")
            n=int(lengths[0])
            require(self.headers.get_content_type()=="application/json" and 0<n<=16<<20,
                    "Choose a JSON request up to 16 MiB. Use local file references for large data.")
            body=self.rfile.read(n)
            require(len(body)==n,"Incomplete input")
            d=loads(body)
            require(type(d)is dict and isinstance(d.get("action"),str),"Missing action")
            if d["action"]=="shutdown":
                require(not self.server.studio.lock.locked(),"An operation is in progress")
                self._send(200,dict(result=True))
                threading.Thread(target=self.server.shutdown,daemon=True).start()
                return
            from . import terms
            if d["action"]=="terms":
                result=dict(text=terms.TEXT,key=terms.KEY,accepted=terms.accepted())
            elif d["action"]=="terms_accept":
                require(d.get("agree") is True,"Agreement required")
                result=terms.consent(d["key"])
            else:
                require(terms.accepted(),"Read and accept the application agreement before starting.")
                result=self.server.studio.run(d)
            self._send(200,dict(result=result))
        except Exception as exc:
            message=str(exc).strip()[:1100]or type(exc).__name__
            if isinstance(exc,KeyError):message="Missing key or selection "+message
            self._send(400,dict(error=message))


def _open_browser(url):
    if sys.platform=="win32":
        for location in ("ProgramFiles(x86)","ProgramFiles","LOCALAPPDATA"):
            base=os.environ.get(location)
            if not base:continue
            edge=Path(base)/"Microsoft/Edge/Application/msedge.exe"
            if edge.is_file():
                subprocess.Popen([str(edge),url],shell=False)
                return True
    return webbrowser.open(url)


def serve(folder,*,inputs=None,trusted=False,port=0,launch=True,engines=None):
    """Start a foreground session. Ctrl+C closes the listener without deleting any workspace files."""
    studio=Studio(folder,inputs=inputs,trusted=trusted,engines=engines)
    with LocalServer(studio,port=port)as server:
        print("Neuron Workshop 210.2 · local session",flush=True)
        print("Inputs   ",studio.inputs,flush=True)
        print("Workspace",studio.root,flush=True)
        for name,p in (engines or {}).items():
            print("Trusted local engine",name,p.identity,flush=True)
        print("Keep this session link private. Use Ctrl+C to close.",flush=True)
        print(server.url,flush=True)
        if launch:
            try:
                _open_browser(server.url)
            except OSError:
                print("Open the link above in your browser.",flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            studio.pause.set()
    return dict(status="closed")
