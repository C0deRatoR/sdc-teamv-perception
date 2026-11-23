"""Sends each frame's decision to the car's Arduino (firmware/car/car.ino) as one byte.

The port is the HC-05 Bluetooth serial port (/dev/rfcomm0 on Linux, COMx on Windows) or the
Arduino's USB port (/dev/ttyACM0) for bench tests. The Arduino stops the car by itself if bytes stop
arriving for 500 ms, so a dropped link or a frozen laptop is safe.
"""

import serial

import config
from policy import Command

COMMAND_BYTES: dict[Command, bytes] = {
    Command.GO: b"G",
    Command.SLOW: b"S",
    Command.STOP: b"X",
    Command.STEER_LEFT: b"L",
    Command.STEER_RIGHT: b"R",
}


class CarLink:
    def __init__(self, port: str) -> None:
        try:
            # A short write timeout keeps a dropped Bluetooth link from freezing the video loop.
            self._serial = serial.Serial(port, config.CAR_BAUD, write_timeout=0.05)
        except serial.SerialException as error:
            raise SystemExit(
                f"Could not open car port {port!r}: {error}. "
                "Is the HC-05 paired and bound to that port (see README, 'Driving the car')?"
            ) from error
        self._failing = False

    def send(self, command: Command) -> None:
        try:
            self._serial.write(COMMAND_BYTES[command])
        except serial.SerialException as error:
            # The car stops itself when bytes stop arriving, so keep the demo running and say so once.
            if not self._failing:
                print(f"Car link lost ({error}); the car stops itself until bytes get through again")
            self._failing = True
            return
        if self._failing:
            print("Car link back")
        self._failing = False

    def close(self) -> None:
        self.send(Command.STOP)
        self._serial.close()
