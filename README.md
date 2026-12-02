# Nonogram solver

A deterministic solver for nonogram (picross) puzzles, written as a single dependency-free JavaScript file (`main.ts`, Node built-ins only).

It combines exact line solving (an automaton DP over each row and column clue), constraint propagation to a fixed point, probing with exact search, and belief propagation for the large boards. All work is metered by a deterministic unit budget — no clocks, no randomness — so repeated runs produce byte-identical output.

Built for make.fun's "Build the best nonogram solver" bounty. It reads puzzles from `MAKEFUN_INPUT_DIR` (default `/input`), one `puzzle.txt` per instance folder, and writes a `solution.txt` grid per instance to `MAKEFUN_OUTPUT_DIR` (default `/output`).
