#!/usr/bin/env python3
# File name   : server.py
# Author      : Mickael Le Gentil
# Date        : 2026/12/15
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from urllib.parse import urlsplit

from hardwareStatus import HardwareStatus
from opencvCamera import OpenCVCamera
from robotLight import Adeept_SPI_LedPixel

HOST = "0.0.0.0"
PORT = 8080
PAGE = Path(__file__).with_name("index.html").read_bytes()


class PageHandler(BaseHTTPRequestHandler):
    camera = None

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/video_feed":
            self.serve_video()
        elif path == "/api/models":
            self.send_json(
                200,
                {
                    "models": self.camera.available_models(),
                    "selected": self.camera.active_model,
                },
            )
        elif path == "/":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(PAGE)))
            self.end_headers()
            self.wfile.write(PAGE)
        else:
            self.send_error(404)

    def do_POST(self):
        if urlsplit(self.path).path != "/api/model":
            self.send_error(404)
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self.send_json(400, {"error": "En-tête Content-Length invalide."})
            return
        if content_length <= 0 or content_length > 1024:
            self.send_json(400, {"error": "Taille de requête invalide."})
            return

        try:
            payload = json.loads(self.rfile.read(content_length))
        except (json.JSONDecodeError, UnicodeDecodeError):
            self.send_json(400, {"error": "Corps JSON invalide."})
            return
        model_id = payload.get("model") if isinstance(payload, dict) else None
        if not isinstance(model_id, str):
            self.send_json(400, {"error": "Le champ « model » est requis."})
            return

        try:
            selected = self.camera.select_model(model_id)
        except ValueError as error:
            self.send_json(400, {"error": str(error)})
            return
        self.send_json(200, {"selected": selected})

    def send_json(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def serve_video(self):
        frame_id = 0
        try:
            first_frame = self.camera.next_frame(frame_id)
        except (RuntimeError, TimeoutError) as error:
            self.log_error("Flux OpenCV indisponible : %s", error)
            self.send_error(503, "Le flux vidéo de la caméra est indisponible.")
            return

        if first_frame is None:
            self.send_error(503, "La capture vidéo est arrêtée.")
            return

        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

        frame_id, frame = first_frame
        try:
            while True:
                self.write_frame(frame)
                next_frame = self.camera.next_frame(frame_id)
                if next_frame is None:
                    return
                frame_id, frame = next_frame
        except (BrokenPipeError, ConnectionResetError):
            return
        except (RuntimeError, TimeoutError) as error:
            self.log_error("Flux vidéo interrompu : %s", error)

    def write_frame(self, frame):
        self.wfile.write(
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n"
            + f"Content-Length: {len(frame)}\r\n\r\n".encode("ascii")
            + frame
            + b"\r\n"
        )
        self.wfile.flush()


def stop_led_animation(led):
    led.pause()
    led.set_all_led_color(0, 0, 0)
    led.led_close()


def main():
    with ExitStack() as cleanup:
        camera = OpenCVCamera()
        cleanup.callback(camera.close)

        status = HardwareStatus()
        cleanup.callback(status.close)
        status.start()

        led = Adeept_SPI_LedPixel(5, 10, daemon=True)
        if led.check_spi_state() != 0:
            led.start()
            cleanup.callback(stop_led_animation, led)
            led.breath(70, 70, 255)
        else:
            print("Animation LED désactivée : SPI indisponible.")

        server = ThreadingHTTPServer((HOST, PORT), PageHandler)
        cleanup.callback(server.server_close)
        PageHandler.camera = camera
        server.daemon_threads = True
        print(f"Page web : http://<IP-du-Raspberry-Pi>:{PORT}/")
        print(f"Flux vidéo : http://<IP-du-Raspberry-Pi>:{PORT}/video_feed")
        print(
            "Caméra directe Picamera2 avec encodage JPEG OpenCV, "
            "affichage OLED IP/tension et animation LED RGB.",
            flush=True,
        )
        server.serve_forever()


if __name__ == "__main__":
    main()
