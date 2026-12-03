# Flashing the Uno from a Raspberry Pi

The Uno's USB chip (ATmega16U2) is dead, so the Pi's GPIO UART talks to the Uno's bootloader on pins
0/1 instead. The Uno still runs `firmware/car/car.ino` unchanged.

## Wiring

Disconnect the car battery and the L298N first; the Pi powers the Uno.

| Pi pin            | Uno                                      |
| ----------------- | ---------------------------------------- |
| 2 (5V)            | 5V                                       |
| 6 (GND)           | GND                                      |
| 8 (GPIO14, TX)    | pin 0 (RX)                               |
| 10 (GPIO15, RX)   | pin 1 (TX) through 1 kΩ                  |
| 10 (GPIO15, RX)   | 2 kΩ to GND                              |

The 1 kΩ / 2 kΩ divider is mandatory: it drops the Uno's 5 V TX to about 3.3 V. 5 V straight into a
Pi GPIO can kill the Pi. The Uno's TX/RX LEDs won't blink (they are driven by the dead USB chip) and
the HC-05 on pins 10/11 is not involved.

## One-time Pi setup

1. `sudo raspi-config` → Interface Options → Serial Port: login shell **No**, hardware **Yes**, then
   reboot.
2. `sudo apt install avrdude picocom`

## Build the hex (on the laptop)

```bash
arduino-cli compile --fqbn arduino:avr:uno firmware/car --output-dir build
scp build/car.ino.hex <pi>:
```

## Flash (on the Pi)

```bash
./flash_uno.sh car.ino.hex            # port defaults to /dev/serial0
```

The Pi UART has no DTR line, so you reset the Uno by hand: hold its RESET button when the script
says so, and let go on "RELEASE now!". It retries up to 3 times. Afterwards,
`picocom -b 115200 /dev/serial0` shows the car's status lines (exit with Ctrl-A Ctrl-X).
