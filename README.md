\# Robot navigation basics



A grid path planner (A\*) with a safety margin around obstacles, and tests.



\## What it does

\- A\* search on an occupancy grid, four-way moves

\- Obstacle inflation: each obstacle grows by a margin before planning

\- Tests that check a route is found, no route is reported when walled off, and the margin is correct



\## Run it

&#x20;   python -m pytest test\_planner.py -v



\## Status

Three tests pass on Windows, Python 3.12.

