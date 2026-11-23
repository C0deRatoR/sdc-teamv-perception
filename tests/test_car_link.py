from car_link import COMMAND_BYTES
from policy import Command


def test_every_command_has_a_byte_the_firmware_understands() -> None:
    assert set(COMMAND_BYTES) == set(Command)
    assert all(b in (b"G", b"S", b"X", b"L", b"R") for b in COMMAND_BYTES.values())
