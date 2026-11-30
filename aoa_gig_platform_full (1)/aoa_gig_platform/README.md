# Cooperative Gig Services Platform - AOA Project

Algorithms used: Greedy matching, Hungarian algorithm, Dijkstra, Heap Top-K,
Weighted Interval Scheduling (DP), proportional profit sharing.

## Requirements
- Python 3.8 or newer. No external libraries needed.

## Website (double-click)
Open `gig_coop_website.html` in Chrome or Edge. Pages: Home, Request service, Find workers, Co-op desk, My work, Profit share, How it works. Data is saved in the browser.

## Older single-page demo

Open `gig_platform_app.html` in Chrome or Edge. No install needed. It has five tabs: matching, routing, top providers, day planner, profit share.

## How to run the Python version
1. Unzip the folder and open a terminal inside it.
2. Run the demo and benchmark:
       python gig_platform.py
   (use `python3` on Linux/Mac)
3. Run the correctness tests:
       python test_gig_platform.py

## Files
- gig_platform.py       - all six modules + demo + benchmark
- test_gig_platform.py  - unit tests (Hungarian and DP checked against brute force)

## Complexity
| Module | Algorithm | Time |
|---|---|---|
| 1 | Greedy matching | O(n*m) |
| 2 | Hungarian | O(n^2*m) |
| 3 | Dijkstra (heap) | O((V+E) log V) |
| 4 | Top-K min-heap | O(n log k) |
| 5 | Weighted interval DP | O(n log n) |
| 6 | Profit sharing | O(w) |
