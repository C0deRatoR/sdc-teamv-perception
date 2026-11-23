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
