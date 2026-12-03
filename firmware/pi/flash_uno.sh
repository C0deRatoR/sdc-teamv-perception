#!/usr/bin/env bash
# Flash a prebuilt .hex onto the Uno over the Pi's GPIO UART (replaces the Uno's dead USB chip).
# Usage: ./flash_uno.sh car.ino.hex [port]    Wiring and setup: README.md next to this file.
set -euo pipefail

[[ $# -ge 1 ]] || { echo "usage: $0 car.ino.hex [port]" >&2; exit 1; }
HEX=$1
PORT=${2:-/dev/serial0}
TRIES=3

die() { echo "error: $*" >&2; exit 1; }

[[ -f $HEX ]] || die "hex file not found: $HEX"

SERIAL_FIX="sudo raspi-config -> Interface Options -> Serial Port: login shell No, hardware Yes, then reboot"
[[ -e $PORT ]] || die "$PORT does not exist. Enable the UART: $SERIAL_FIX"

# A login console on the UART would eat avrdude's bytes.
DEV=$(basename "$(readlink -f "$PORT")")
for tty in "$DEV" ttyS0 ttyAMA0; do
  if systemctl is-active --quiet "serial-getty@$tty" 2>/dev/null; then
    die "a login console (serial-getty@$tty) is holding the UART. Turn it off: $SERIAL_FIX"
  fi
done
for f in /boot/firmware/cmdline.txt /boot/cmdline.txt; do
  if [[ -f $f ]] && grep -qE "console=(serial0|ttyS0|ttyAMA0|$DEV)\b" "$f"; then
    die "$f sends the kernel console to the UART. Turn it off: $SERIAL_FIX"
  fi
done

command -v avrdude >/dev/null || die "avrdude not installed. Run: sudo apt install avrdude"

# shortcut: manual reset because Pi UART has no DTR; wire GPIO→100nF→RESET to automate if this gets annoying
for ((try = 1; try <= TRIES; try++)); do
  echo "Attempt $try/$TRIES: HOLD the Uno's RESET button now."
  for n in 3 2 1; do echo "  $n..."; sleep 1; done
  echo "RELEASE now!"
  if avrdude -c arduino -p m328p -P "$PORT" -b 115200 -U flash:w:"$HEX":i; then
    echo "Flashed. Watch the serial output with: picocom -b 115200 $PORT  (exit: Ctrl-A Ctrl-X)"
    exit 0
  fi
  echo "avrdude failed (\"not in sync\" usually means the release was too early or too late)." >&2
done
die "flashing failed after $TRIES attempts. Check the wiring and the 1k/2k divider on the Pi's RX pin."
