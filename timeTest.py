#!/usr/bin/python
# File name   : timeTest.py
# Author      : Mickael Le Gentil
# Date        : 2026/02/05
import time
from gpiozero import PWMOutputDevice

BUZZER_PIN = 18  # Utilisation d'une broche compatible PWM (ex: GPIO 18)
FREQUENCE_BIP = 1000  # Fréquence en Hz (La note : 1000Hz est un bip standard)
FREQUENCE_PWM = 5000  # Fréquence de PWM pour le contrôle de la tonalité (10kHz est une bonne valeur pour les buzzers)

buzzer = None

try:
    buzzer = PWMOutputDevice(BUZZER_PIN, active_high=True, initial_value=0.2, frequency=FREQUENCE_PWM)
except Exception as error:
    print(f"Initialisation gpiozero ignorée: {error}")

PERIOD = 1.0 / FREQUENCE_BIP  # Période du signal en secondes
HALF_PERIOD = PERIOD / 2

try:
    while True:
        # pass
        start = time.perf_counter()
        target = start + HALF_PERIOD

        if buzzer is not None:
            buzzer.toggle()  # Inverser l'état du buzzer (ON/OFF)

        while time.perf_counter() < target:
            pass  # Attendre une demi-période à partir de start

        end = time.perf_counter()
        print(f"{end - start:.4f}")
except KeyboardInterrupt:
    pass
finally:
    if buzzer is not None:
        buzzer.off()
        buzzer.close()