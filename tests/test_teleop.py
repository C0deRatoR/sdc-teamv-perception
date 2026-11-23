import teleop


def test_held_command_expires_to_stop():
    link = teleop.Link("00:00:00:00:00:00")
    assert link.current() == "X"  # nothing sent yet
    link.set("G")
    assert link.current() == "G"
    link._updated -= teleop.HOLD_S + 0.01  # the browser stopped refreshing
    assert link.current() == "X"
