# Nonogram solver — make.fun entry

An exact nonogram solver for make.fun's "Build the best nonogram solver, 2 December 2026" bounty
(nonogram-solver-01-run-20261202, $150 USDC).

`main.ts` (Node 22, no dependencies) reads each puzzle from `/input/<id>/puzzle.txt` and writes a grid
satisfying every row and column clue to `/output/<id>/solution.txt`. Method: exact line deduction by
dynamic programming over block placements, constraint propagation over rows and columns, and depth-first
search branching over the completions of the most constrained line, under a fixed work budget counted in
line analyses (never the clock), so two executions on the same set write the same bytes.

Practice set (in the competition kit): 500,000 of 1,000,000 (5 of 10 puzzles solved exactly), against the
house baseline line-guess 1.0.0's 200,000 on the same set.
