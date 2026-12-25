"""A stand-in for the ground station's program, for the tests of the dashboard. It is asked as
`air65 station` is, says how it was asked, and counts how often. Told to be the real one, it ends
at once with a word on why. Asked for /end, it ends."""

import argparse
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import override

from air65.dashboard.flying import AFAR, OURS


class Handler(BaseHTTPRequestHandler):
    asked = 0

    @override
    def log_message(self, format: str, *args: object) -> None:
        pass

    def do_GET(self) -> None:
        Handler.asked += 1
        given = self.rfile.read(int(self.headers.get("Content-Length") or 0)).decode()
        told = {
            "path": self.path,
            "asked": self.asked,
            "argv": sys.argv[1:],
            "pid": os.getpid(),
            "afar": self.headers.get(AFAR),
            "ours": self.headers.get(OURS),
            "body": given,
        }
        body = json.dumps(told | {"said_by": os.environ.get("SAID_BY")}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        if self.path == "/end":
            threading.Thread(target=self.server.shutdown).start()

    def do_POST(self) -> None:
        self.do_GET()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulate", action="store_true")
    parser.add_argument("--port", type=int)
    parser.add_argument("--site", type=int)
    args = parser.parse_args()
    if not args.simulate:
        sys.exit("no drone here")
    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
