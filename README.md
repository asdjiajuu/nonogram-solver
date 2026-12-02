# Nonogram Solver

[![make.fun](https://img.shields.io/badge/make.fun-bounty-blue)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![Node 22](https://img.shields.io/badge/node-22-green)](https://nodejs.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A deterministic nonogram (paint-by-numbers) solver for make.fun's
[Build the best nonogram solver, 2 December 2026](https://make.fun/bounty/nonogram-solver-01-run-20261202)
bounty ($150 in USDC). One program answers all 10 instances of a set in a
single run: exact line propagation (forward/backward DP over block
placements), placement probing, full cell probing, and depth-first search
branching on the most constrained line's placements. Every budget is counted
in line analyses, never in wall-clock time, so two runs on one set write the
same bytes.

Practice set: **600,000 / 1,000,000** (6 of 10 instances solved, all 10
answered in format, whole set in ~10 s of the 60 s wall).
