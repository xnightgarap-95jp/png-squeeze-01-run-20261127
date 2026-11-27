[![make.fun](https://make.fun/badge/png-squeeze-01-run-20261127.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127)

# png-squeeze-01-run-20261127

Squeeze screenshots into the smallest PNG. A single-file Node 22 program
(stdlib only) that reads the 8 stored 1280x720 RGBA screenshots from
`/input/<id>/image.png` and writes exact, smaller PNGs to
`/output/<id>/image.png`.

How it works:

- Decodes each PNG to RGBA, then picks the smallest exact representation:
  palette (colour type 3) when at most 256 distinct colours, grey (type 0)
  when R == G == B everywhere, grey+alpha / RGB / RGBA otherwise, with a
  tRNS key when a single transparent colour covers all transparency.
- Per scanline, tries the 5 PNG filters (plus per-row best by a short zlib
  run, plus min-absolute-sum and fewest-distinct-pairs heuristics) and
  ranks the resulting filterings by a full zlib level-6 run, keeping the
  smallest.
- Compresses the winner with a from-scratch DEFLATE encoder: an
  optimal-parsing shortest path over literal/match choices, weighing
  non-dominated (length, distance) pairs from the hash chains under the
  fixed-Huffman cost model, then per-block dynamic Huffman with
  length-limited (package-merge) codes, fixed-Huffman and stored
  fallbacks per block. Keeps whichever of that and zlib level 9 is
  smaller; the custom stream is verified by inflating it again before
  use. Falls back to Paeth RGBA level 9 if anything fails.
- Deterministic: no clock or randomness anywhere, so two runs produce
  byte-identical outputs. Budgeted by work, not by clock.

Practice set (kit scorer): **715,689** total, passed, all 8 exact
(baseline fixed-paeth: 420,399). Runtime ~48 s of the 60 s wall budget.
