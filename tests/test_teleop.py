import teleop


def test_held_command_expires_to_stop():
    link = teleop.Link("00:00:00:00:00:00")
    assert link.current() == "X"  # nothing sent yet
    link.set("G")
    assert link.current() == "G"
    link._updated -= teleop.HOLD_S + 0.01  # the browser stopped refreshing
    assert link.current() == "X"


def test_payload_carries_lights_and_held_horn():
    link = teleop.Link("00:00:00:00:00:00")
    link.set("G")
    link.lights = "O"
    assert link.payload() == b"GO"
    link.honk()
    assert link.payload() == b"GOH"
    link._horn -= teleop.HOLD_S + 0.01  # horn button released
    assert link.payload() == b"GO"


def test_parse_status_reads_the_uno_status_line():
    status = teleop.parse_status("cmd=G d=42cm ttc=1.5 irL=0 irR=1 dark=0 brake=1\r\n")
    assert status == {"cmd": "G", "distance_cm": 42, "ir_left": False, "ir_right": True, "braking": True}


def test_parse_status_rejects_partial_lines():
    assert teleop.parse_status("=0 irR=1 dark=0 brake=0") is None  # first line after the port opens
    assert teleop.parse_status("cmd=G d=4?cm irL=0 irR=0 brake=0") is None
