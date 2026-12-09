# Historical approximately 300M-token pilots

Recovered from miniple-data:/runs on 2026-12-08. Files retain the original
run directory name followed by the artifact filename. Checkpoints remain off Git.

- off_1ada60eee743: initial segment, last logged completed update 550;
  its only retained checkpoint used for resume was at update 500.
  execution.json is absent; the initial process duration and unlogged work
  cannot be recovered exactly.
- off_bd35a89eff6f: resumed from the SHA256-checked update-500 checkpoint;
  completed update 1831. Its execution record covers this segment only.
- eager_e4564975e9e6: uninterrupted scratch run to update 1831.

The retained off endpoint is 299,991,040 tokens, but total attempted exposures
are at least (550 + 1831 - 500) * 163840 = 308,183,040. Eager consumes
299,991,040 tokens. Preserve this negative evidence; no equal-exposure or
end-to-end timing win can be inferred from this pilot pair. Final diagnostic
CE is off 3.6320015565 and eager 3.6317881569.

Raw logs, exact command arrays, source hashes and available segment timers
are committed here; runs.md indexes all three attempts. No absent execution
record was reconstructed or invented.
