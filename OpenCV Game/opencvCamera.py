import threading
from pathlib import Path

import cv2
from picamera2 import Picamera2

from ar_overlay import AugmentedReality


class OpenCVCamera:
    def __init__(self, width=640, height=360):
        self._detection_scale = 0.75
        self._augmented_reality = AugmentedReality((width, height))
        cascade_path = (
            Path(__file__).with_name("haarcascade_frontalface_default.xml"),
            Path("/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml"),
            Path("/usr/share/opencv/haarcascades/haarcascade_frontalface_default.xml"),
        )
        cascade_file = next((path for path in cascade_path if path.is_file()), None)
        if cascade_file is None:
            raise FileNotFoundError(
                "Classificateur de visage OpenCV introuvable. "
                "Installez le paquet de données Haar d'OpenCV."
            )
        self._face_detector = cv2.CascadeClassifier(str(cascade_file))
        if self._face_detector.empty():
            raise RuntimeError(f"Impossible de charger le classificateur {cascade_file}.")

        self._camera = Picamera2()
        self._camera.configure(
            self._camera.create_video_configuration(
                main={"size": (width, height), "format": "RGB888"},
                buffer_count=4,
                queue=True,
            )
        )
        self._camera.start()

        self._condition = threading.Condition()
        self._frame_id = 0
        self._frame = None
        self._error = None
        self._stopping = threading.Event()
        self._thread = threading.Thread(
            target=self._capture_frames,
            name="opencv-camera-capture",
            daemon=True,
        )
        self._thread.start()

        try:
            if self.next_frame(0) is None:
                raise RuntimeError("La caméra s'est arrêtée avant de fournir une image.")
        except (RuntimeError, TimeoutError):
            self.close()
            raise

    @property
    def active_model(self):
        return self._augmented_reality.active_model

    def available_models(self):
        return self._augmented_reality.available_models()

    def select_model(self, model_id):
        return self._augmented_reality.select_model(model_id)

    def _capture_frames(self):
        try:
            while not self._stopping.is_set():
                frame = self._camera.capture_array()
                frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                # frame = self._draw_face_boxes(frame)
                frame = self._augmented_reality.apply(frame)
                success, encoded_frame = cv2.imencode(".jpg", frame)
                if not success:
                    raise RuntimeError("OpenCV n'a pas pu encoder l'image en JPEG.")

                with self._condition:
                    self._frame_id += 1
                    self._frame = encoded_frame.tobytes()
                    self._condition.notify_all()
        except Exception as error:
            with self._condition:
                self._error = error
                self._condition.notify_all()
        finally:
            self._stopping.set()
            with self._condition:
                self._condition.notify_all()

    def _draw_face_boxes(self, frame):
        analysis_frame = cv2.resize(
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
            None,
            fx=self._detection_scale,
            fy=self._detection_scale,
            interpolation=cv2.INTER_AREA,
        )
        locations = self._face_detector.detectMultiScale(
            analysis_frame,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
        )

        for x, y, width, height in locations:
            x1 = round(x / self._detection_scale)
            y1 = round(y / self._detection_scale)
            x2 = round((x + width) / self._detection_scale)
            y2 = round((y + height) / self._detection_scale)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                "Visage",
                (x1, max(y1 - 8, 18)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )
        return frame

    def next_frame(self, previous_frame_id):
        with self._condition:
            frame_ready = self._condition.wait_for(
                lambda: (
                    self._frame_id != previous_frame_id
                    or self._error is not None
                    or self._stopping.is_set()
                ),
                timeout=5,
            )
            if not frame_ready:
                raise TimeoutError("Aucune nouvelle image de la caméra reçue en 5 secondes.")
            if self._error is not None:
                raise RuntimeError("La capture de la caméra a échoué.") from self._error
            if self._stopping.is_set():
                return None
            return self._frame_id, self._frame

    def close(self):
        self._stopping.set()
        self._thread.join(timeout=5)
        if self._thread.is_alive():
            raise TimeoutError("Le thread de capture caméra ne s'est pas arrêté.")
        self._camera.stop()
        self._camera.close()
