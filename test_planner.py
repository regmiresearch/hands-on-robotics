import numpy as np
from grid_planner import make_grid, inflate, astar

def test_path_found_on_open_grid():
    grid = np.zeros((10, 10), dtype=int)           # no obstacles
    path = astar(grid, (0, 0), (9, 9))
    assert path is not None
    assert path[0] == (0, 0)                       # starts at the start cell
    assert path[-1] == (9, 9)                      # ends at the goal

def test_no_path_when_walled_off():
    grid = np.zeros((10, 10), dtype=int)
    grid[:, 5] = 1                                 # a full wall, no gap
    assert astar(grid, (0, 0), (0, 9)) is None     # the planner must say no route exists

def test_inflate_adds_margin():
    grid = np.zeros((7, 7), dtype=int)
    grid[3, 3] = 1                                 # one blocked cell
    out = inflate(grid, radius=1)
    assert out.sum() == 9                          # it grows to a 3 by 3 block