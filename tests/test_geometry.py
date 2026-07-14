from app.geometry import Point, angle_degrees, absolute_segment_tilt_from_vertical


def test_right_angle():
    a = Point(1, 0)
    b = Point(0, 0)
    c = Point(0, 1)
    assert round(angle_degrees(a, b, c), 5) == 90.0


def test_straight_angle():
    a = Point(-1, 0)
    b = Point(0, 0)
    c = Point(1, 0)
    assert round(angle_degrees(a, b, c), 5) == 180.0


def test_vertical_tilt():
    top = Point(0, 0)
    bottom = Point(0, 1)
    assert round(absolute_segment_tilt_from_vertical(top, bottom), 5) == 0.0
