import heapq
import numpy as np
import matplotlib.pyplot as plt

def make_grid(h=40, w=60):
    grid = np.zeros((h, w), dtype=int)   # 0 = free space, 1 = obstacle
    grid[0:30, 20] = 1                  # a wall with a gap
    grid[18, 20] = 0
    grid[5:15, 40] = 1                   # a second obstacle
    return grid

def astar(grid, start, goal):
    h, w = grid.shape

    def heuristic(a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    open_set = [(heuristic(start, goal), 0, start)]
    came_from = {}
    best_cost = {start: 0}

    while open_set:
        _, cost, cur = heapq.heappop(open_set)
        if cur == goal:
            path = [cur]
            while cur in came_from:
                cur = came_from[cur]
                path.append(cur)
            return path[::-1]
        r, c = cur
        for dr, dc in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and grid[nr, nc] == 0:
                nxt = (nr, nc)
                new_cost = cost + 1
                if new_cost < best_cost.get(nxt, float("inf")):
                    best_cost[nxt] = new_cost
                    came_from[nxt] = cur
                    heapq.heappush(open_set, (new_cost + heuristic(nxt, goal), new_cost, nxt))
    return None

def inflate(grid, radius=1):
    h, w = grid.shape
    out = grid.copy()
    for r in range(h):
        for c in range(w):
            if grid[r, c] == 1:
                for dr in range(-radius, radius + 1):
                    for dc in range(-radius, radius + 1):
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < h and 0 <= nc < w:
                            out[nr, nc] = 1
    return out
if __name__ == "__main__":
    grid = inflate(make_grid(), radius=1)
    start, goal = (5, 5), (30, 50)
    path = astar(grid, start, goal)
    print("path length:", len(path) if path else "no path found")

    plt.imshow(grid, cmap="gray_r")
    if path:
        rows, cols = zip(*path)
        plt.plot(cols, rows, "r-", linewidth=2)
    plt.plot(start[1], start[0], "go")
    plt.plot(goal[1], goal[0], "b*", markersize=12)
    plt.title("A* path on an occupancy grid")
    plt.show()