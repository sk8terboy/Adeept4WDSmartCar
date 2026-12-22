import fcntl
import socket
import statistics
import struct
import threading
from collections import deque


class HardwareStatus:
    ADC_REFERENCE = 4.93
    BATTERY_DIVISION_RATIO = 1000 / (3000 + 1000)
    ADC_ADDRESS = 0x48
    ADC_COMMAND = 0x84

    def __init__(self):
        self._stop_event = threading.Event()
        self._thread = threading.Thread(
            target=self._update_status,
            name="hardware-status",
            daemon=True,
        )
        self._ip_address = self._get_ip_address()
        self._display = self._open_display()
        self._bus = self._open_adc()
        self._voltage_text = (
            "Tension: mesure..." if self._bus is not None else "Tension: indisponible"
        )
        self._draw_status()

    @staticmethod
    def _get_ip_address():
        interface = b"wlan0"
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as connection:
                address = fcntl.ioctl(
                    connection.fileno(),
                    0x8915,
                    struct.pack("256s", interface),
                )
            return socket.inet_ntoa(address[20:24])
        except OSError as error:
            print(f"Adresse IP wlan0 indisponible : {error}")
            return "indisponible"

    @staticmethod
    def _open_display():
        try:
            from luma.core.interface.serial import i2c
            from luma.oled.device import ssd1306

            return ssd1306(i2c(port=1, address=0x3C), rotate=0)
        except (ImportError, OSError, RuntimeError) as error:
            print(f"Écran OLED indisponible : {error}")
            return None

    @staticmethod
    def _open_adc():
        try:
            from smbus import SMBus

            return SMBus(1)
        except (ImportError, OSError) as error:
            print(f"Convertisseur ADC de batterie indisponible : {error}")
            return None

    def start(self):
        if self._bus is not None:
            self._thread.start()

    def _draw_status(self):
        if self._display is None:
            return

        try:
            from luma.core.render import canvas

            with canvas(self._display) as draw:
                draw.text((0, 0), f"IP: {self._ip_address}", fill="white")
                draw.text((0, 16), self._voltage_text, fill="white")
        except (OSError, RuntimeError) as error:
            print(f"Écriture sur l'écran OLED impossible : {error}")
            self._display = None

    def _update_status(self):
        readings = deque(maxlen=10)
        while not self._stop_event.wait(0.1):
            try:
                adc_value = self._bus.read_byte_data(
                    self.ADC_ADDRESS,
                    self.ADC_COMMAND,
                )
            except OSError as error:
                print(f"Lecture de la tension batterie impossible : {error}")
                self._voltage_text = "Tension: indisponible"
                self._draw_status()
                self._bus.close()
                self._bus = None
                return

            voltage = (
                adc_value
                / 255.0
                * self.ADC_REFERENCE
                / self.BATTERY_DIVISION_RATIO
            )
            readings.append(voltage)
            if len(readings) < readings.maxlen:
                continue

            median = statistics.median(readings)
            filtered_readings = [
                value for value in readings if abs(value - median) < 1
            ]
            if filtered_readings:
                average_voltage = sum(filtered_readings) / len(filtered_readings)
                self._voltage_text = f"Tension: {average_voltage:.2f} V"
                self._draw_status()
            readings.clear()

    def close(self):
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2)
            if self._thread.is_alive():
                raise TimeoutError("Le thread de statut matériel ne s'est pas arrêté.")
        if self._bus is not None:
            self._bus.close()
            self._bus = None
