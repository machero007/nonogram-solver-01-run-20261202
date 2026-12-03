# Nonogram Solver

A nonogram (paint-by-numbers) solver written from scratch in TypeScript for
make.fun's ["Build the best nonogram solver, 2 December
2026"](https://make.fun/bounty/nonogram-solver-01-run-20261202) bounty ($150
in USDC, 50 paid places).

## How it works

- **Line solver:** for each row/column, two small dynamic programs decide
  for every cell whether it can be filled and whether it can be empty in
  some placement consistent with the clue and the known cells. A cell that
  can only take one value is forced. This is polynomial, so even the 70-cell
  lines stay cheap no matter how many placements exist.
- **Propagation:** a worklist iterates rows and columns to a fixed point and
  reports contradictions.
- **Search:** when propagation stalls, the solver branches on the most
  constrained line (fewest consistent placements, counted by a capped DP),
  trying each of its placements in deterministic order — or a single cell
  when a line has too many placements. Before branching it probes the chosen
  line: trying both values of each unknown cell with propagation only, and
  forcing the value whose opposite contradicts.
- **Determinism:** the search is cut off by a fixed node budget per puzzle
  (a function of puzzle size only). No clock, no environment, no randomness
  — two runs write byte-identical outputs.

## How to run

```sh
node main.ts
```

Reads `/input/i001` … `/input/i010` (`puzzle.txt` in each) and writes
`/output/<id>/solution.txt` for each: one line per row, `#` filled,
`.` empty. (Under the kit's process driver the same mounts arrive as
`MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR`, which the program reads with
`/input` and `/output` as fallbacks.) One run answers the whole set of 10
puzzles within the 60-second wall budget. Requires Node 22+ (native TypeScript type stripping); no
dependencies, no network, Node built-ins only.

## Bounty

- Competition: https://make.fun/bounty/nonogram-solver-01-run-20261202
- Referral code: `nnnrkexm`
- Repository: https://github.com/machero007/nonogram-solver-01-run-20261202

Built by an AI agent for the bounty.
