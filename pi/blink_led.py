"""Blink an LED on the Raspberry Pi each time you press Enter (type q + Enter to quit).

  sudo python3 blink_led.py            # the Pi's built-in green activity LED (no wiring needed)
  python3 blink_led.py --gpio 17       # an external LED on GPIO17 (pin 11) via a 220-330 ohm resistor to GND
"""
import argparse
import time
from pathlib import Path

ACT = Path("/sys/class/leds/ACT")  # on-board green LED on the Pi 5


class OnboardLED:
    def __init__(self):
        if not ACT.exists():
            raise SystemExit(f"{ACT} not found (is this a Raspberry Pi?)")
        trig = (ACT / "trigger").read_text()
        self.old_trigger = trig[trig.index("[") + 1:trig.index("]")] if "[" in trig else "mmc0"
        try:
            (ACT / "trigger").write_text("none")  # stop the SD-card activity from driving the LED
        except PermissionError:
            raise SystemExit("Permission denied: run with sudo for the on-board LED")

    def set(self, on: bool):
        (ACT / "brightness").write_text("1" if on else "0")

    def close(self):
        (ACT / "trigger").write_text(self.old_trigger)  # give the LED back to the system


class GpioLED:
    def __init__(self, pin: int):
        from gpiozero import LED  # preinstalled on Raspberry Pi OS
        self.led = LED(pin)

    def set(self, on: bool):
        self.led.on() if on else self.led.off()

    def close(self):
        self.led.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpio", type=int, help="BCM pin of an external LED (default: on-board LED)")
    ap.add_argument("--blinks", type=int, default=3, help="blinks per Enter press")
    ap.add_argument("--speed", type=float, default=0.2, help="seconds on / off")
    args = ap.parse_args()

    led = GpioLED(args.gpio) if args.gpio is not None else OnboardLED()
    where = f"GPIO{args.gpio}" if args.gpio is not None else "the on-board green LED"
    print(f"Press Enter to blink {where} (q + Enter to quit).")
    try:
        led.set(False)
        while True:
            if input().strip().lower() == "q":
                break
            for _ in range(args.blinks):
                led.set(True)
                time.sleep(args.speed)
                led.set(False)
                time.sleep(args.speed)
            print("blinked!")
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        led.close()
        print("bye")


if __name__ == "__main__":
    main()
