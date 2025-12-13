from enum import Enum

class Macro(Enum):
    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3
    A = 4
    B = 5
    HOLD_UP = 6
    HOLD_DOWN = 7
    HOLD_LEFT = 8
    HOLD_RIGHT = 9
    NOOP = 10

MACRO_FRAMES = {
    Macro.UP:        2,
    Macro.DOWN:      2,
    Macro.LEFT:      2,
    Macro.RIGHT:     2,
    Macro.A:         2,
    Macro.B:         2,
    Macro.HOLD_UP:   6,
    Macro.HOLD_DOWN: 6,
    Macro.HOLD_LEFT: 6,
    Macro.HOLD_RIGHT:6,
    Macro.NOOP: 1,
}
