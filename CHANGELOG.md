# Changelog

## Unreleased

- Preserve `rope_g` under strong relaxation and avoid intermediate overflow
  and underflow in `rope_V` and `crop_zeta` at extreme scales.
- Start universal rotations about x or y from a symmetric construction
  instead of raw random phases: `SeedlessSpec.optimize` (and
  `design_grape_pulse` for three pairs forming such a rotation) first
  optimises a half-length state-to-state pulse and mirrors it into the
  full-length start (Luy et al., JMR 176, 179, 2005). A 180x/90x rotation over
  18 kHz at 10 kHz RF in 1 ms went from trapped on every seed (infidelity
  0.2-0.5, worst transfer near -1) to infidelity ~1e-3 on every seed. Results
  for such specs change for a given `seed`; pass `phases0` for the old start.
- Extend the MCP server beyond Seedless (`design_grape_pulse`: full
  amplitude+phase GRAPE for an isolated spin-1/2 from `Ix`/`Iy`/`Iz` state
  pairs over an offset × B1 ensemble with an RF cap, dense-grid Bloch
  verification, Bruker `.shape` + design JSON; `inspect_waveform` /
  `convert_waveform` for design JSON, waveform CSV/JSON and Bruker shape
  files; `bloch_trajectory`; `waveform_spectrogram`; analytic `rope_pulse` /
  `crop_pulse`). `bloch_offset_profile` now also reads GRAPE design JSONs and
  optionally reports the transfer to a target state with its worst case over a
  B1 grid; its Seedless behaviour is unchanged. New `docs/guide_mcp.md`.
- Add `io.import_csv` (inverse of `export_csv`) and `io.import_bruker_shape`
  (inverse of `export_bruker_shape`, returning amplitude percent, phase degrees
  and the JCAMP tags).
- Bump the version to 0.6.0 and the Claude Code plugin pin to `>=0.6.0`.
- Raise the Python floor to 3.11. Pin `mcp>=2.0,<3` and add lower bounds for
  NumPy and SciPy.
- MCP tools now surface failures as `ToolError`, validate `n_seeds`, and publish a
  typed band schema.
- Validate Seedless kernel inputs (Bloch finiteness, waveform shape) before
  dispatch, so Rust and NumPy raise identical messages.
- Validate `basis` against `dense`, `liouville` and `hilbert`.
- `ControlProblem.freeze` now defaults to `None`.
- Split large modules into `_problem`, `_propagation`, `_hessian`, `_checkpoint`,
  `_line_search`, `_lbfgs`, `_newton` and `_io_common` / `_io_bruker` /
  `_io_jcamp`. Public import paths are unchanged and frozen by
  `tests/test_public_surface.py`.
- Checkpoints: unsigned checkpoints that carry history are refused, and
  `save_checkpoint(..., cp=)` binds a checkpoint to its problem.
- `dir_diff_expm` validates `dt > 0`. Invalid `pwr_levels` now give one unified
  message.
- Make the coherence gate waveform-aware on both backends; dissipation is never
  dropped.
- Native kernels use scale-safe field norms and eigenphases, and check that
  arrays are C-contiguous.
- Validate Seedless B1 weights, B1 scales and rotation angles; `normalise_hs` is
  scale-safe.
- Example PNGs are written without the Matplotlib version string, so output is
  deterministic. Examples share helper modules instead of duplicated code, and
  orphan PNGs are removed.
- Ship `LICENSE` and `py.typed`; trim the sdist.
- CI: Python 3.11/3.12 matrix, formatting gates, a full-suite NumPy fallback job
  and a packaging job. Adopt `ruff format` plus the B/UP/NPY rule sets, `cargo
  fmt`, and zero Clippy allows.
- Report exhausted GRAPE line searches as `line_search_failed`, without marking
  the unchanged waveform as converged.
- Verify MCP pulse designs across every configured B1 scale when reporting and
  saving worst-case fidelity (maximum residual magnetisation for `xycite`).
- Reject Seedless phase arrays and XY waveforms whose lengths disagree with
  `n_steps`, including optimisation inputs and shape exports.
- Evaluate per-step suppression with a single cumulative Bloch pass over the
  offset grid instead of re-propagating every pulse prefix.
- Add pull-request CI for native and NumPy fallback tests, Ruff, mypy, and
  Clippy; run each example only once during snapshot regression checks.
- Evaluate Seedless per-step water suppression with one cumulative adjoint
  sweep in both Rust and NumPy, reducing gradient work from quadratic to linear
  in pulse length while preserving the all-prefix hold objective.
- Speed up density-matrix GRAPE gradients with direct batched matrix products
  instead of planning tensor contractions at every pulse step.
- Remove unused, untested, undocumented helpers: `plotting.plot_ampl_phase`,
  `plotting.plot_crop_robustness`, `plotting.plot_trajectory`,
  `analysis.expectation_values`, `analysis.robustness_histogram`, the
  `analysis.coherence_order_populations` / `correlation_order_populations`
  stubs, `states.apply_prefix` / `apply_suffix`, `operators.assert_square` /
  `assert_hermitian` / `double_comm` / `dense_or_sparse`,
  `spin_system.validate_onresonance`, and the never-wired distortion models
  `distortion_root`, `distortion_single_zero`, `lower_upper_clip` and the
  `*_deriv` variants of `noop` / `single_pole`. `distortion_noop`, `distortion_tanh`
  (+ deriv) and `distortion_single_pole` are unchanged.
- Internal cleanup with no behaviour change: shared scalar validation through
  `_validation`, one anti-Hermitian check shared by `grape` and `_accelerator`,
  one adjoint step in `_seedless_kernel`, and `ocseed.Band.state_pairs` derives
  from `bloch_pairs`.
- Vectorise the NumPy Bloch fallback using the Rust kernel's Rodrigues formula.
  A 512x801 ensemble drops from 3.0 s to 20 ms (more than 50x faster) and agrees
  with Rust to ~1e-13.
- Example figures quantise Bloch-derived curves to 12 decimals at the plot call,
  so both backends write byte-identical PNGs. Committed figures were regenerated
  with matplotlib 3.11.2 and Agg.
- Add `benchmarks/bench_bloch.py`.
- Add `tests/test_bloch_fallback_shape.py` and `tests/test_figures.py`, plus five
  parity and edge-case tests in `tests/test_bloch.py`.
- Add a batched closed-form spin-1/2 ensemble kernel to the NumPy fallback. GRAPE
  ensembles built from single-spin Liouville commutators are evaluated for all members
  in one pass, so an 81-offset methyl gradient drops from 58 ms to 13 ms (about 5x)
  and the methyl/water refine objective from 177 ms to 37 ms. Results agree with the
  per-member path to 1e-13 and with Rust to 1e-12; the native path is unchanged.
- The methyl hub example propagates its time evolution incrementally, giving
  identical trajectories and PNGs.
- Add the `methyl_ensemble_*` rows to `benchmarks/bench_grape_hotpath.py`, plus
  `tests/test_ensemble_kernel.py`, `tests/test_ensemble_dispatch.py` and
  `tests/test_methyl_time_evolution.py`.
- A waveform that is not two-dimensional now raises the same "waveform must be
  two-dimensional" `ValueError` on the native ensemble gradient path as everywhere
  else, instead of a `TypeError` or an unrelated `zip()` error.

## v0.5.0 - 2026-08-15

- Publish on PyPI as `optimalcontrol-nmr` (the bare `optimalcontrol` name is
  blocked by an existing similar project); the import name is unchanged.
- Add an MCP server (`optimalcontrol-mcp`, optional `mcp` dependency) exposing
  the Seedless route to LLM clients over stdio: `design_seedless_pulse`
  (multi-seed optimisation, independent Bloch verification, Bruker `.shape` +
  design-JSON output) and `bloch_offset_profile` (offset response from a
  design JSON).
- Add `ocseed`, a Seedless-style front-end for isolated spin-1/2 pulse design
  (Buchanan et al., *Nat. Commun.* 16, 7276, 2025). `SeedlessSpec` + `Band`
  declare chemical-shift bands carrying one of four restraints (`universal`,
  `s2s`, `xycite`, `suppress`), optimise a constant-amplitude phase-only
  waveform with weighted B1 averaging, and verify it against the Bloch model.
  Reproduces the `methyl_water_binary_symmetric_180` example's published
  worst-case fidelities through the new declarative API.
- Add a native scaled-unitary spin-1/2 kernel (`_seedless_kernel`, Rust
  `seedless_pair_value_gradient` / `seedless_suppress_perstep`) implementing the
  analytic 2x2 propagator and `G = i[V, Iz]` phase gradient of Supplementary
  Note 2.9/2.11/2.12. It matches the general 4x4 Liouville engine to machine
  precision while running the full optimiser ~3x faster (and ~40x faster on the
  per-offset `xycite` restraint); a NumPy fallback covers builds without Rust.
- Add the paper's per-step (`n^2/2`) water suppression restraint
  (`Band(..., "suppress", per_step=True)`, Supplementary Note 2.7): holds `Iz`
  after every prefix of the pulse, bounding transverse build-up that the
  cheaper end-of-pulse hold ignores.

## v0.4.1 - 2026-07-10

- Close validation and representation gaps across GRAPE entry points: native
  ensemble acceleration now falls back for invalid freeze/basis metadata,
  scalar/value-gradient/Hessian/trajectory paths share explicit Hilbert and
  Liouville state rules, zero-dimensional generators are rejected, RF-power
  ensembles validate and receive mean Hessians, and direct propagator requests
  reject ensembles with a clear error.
- Bind optimizer checkpoints to the optimizer and a canonical control-problem
  signature, validate waveform shape on resume, and treat unsigned legacy
  files as waveform-only warm starts. Problem hashes now include penalties and
  canonical numeric array values; custom callable penalties use an explicit
  `__optimalcontrol_provenance__` tag for stable checkpoint/export identity.
- Make explicit `grape_xy_hilbert` and `grape_xy_liouville` calls override the
  stored basis consistently and subtract penalties exactly once for both
  single problems and ensembles.
- Include penalty curvature in `grape_hessian`: when `cp.penalties` is set,
  the penalty Hessian (new `total_penalty_hessian`, central differences of
  the penalty gradient — exact for the quadratic NS/DNS kinds) is subtracted
  from the fidelity Hessian, so the Hessian differentiates the same objective
  as `grape_gradient`. Previously the Newton optimiser paired a penalised
  gradient with a fidelity-only Hessian. Also document that
  `curvilinear_reparameterise` maps onto the closed interval (output reaches
  the bounds exactly once `tanh` saturates in float64).
- Validate finiteness inside the Rust kernels themselves:
  `grape_fidelity_vectors` and `grape_value_gradient_vectors` now raise
  `ValueError` for NaN/Inf inputs, so even direct private-module calls can no
  longer return silent NaN or stall the eigensolver.
- Make `grape_xy` and `grape_xy_and_gradient[0]` agree bitwise on the Rust
  path: the fidelity kernel now accumulates raw per-pair values and applies
  the single `1/(members*pairs)` scale exactly like the gradient kernel,
  instead of averaging per member first.
- Skip the Rust gradient kernel for dissipative problems before marshalling:
  a cheap anti-Hermiticity pre-gate in the gradient wrappers avoids building
  and shipping ensemble arrays the kernel would reject anyway (fidelity
  wrappers are unaffected — that kernel handles dissipative members).
- Reject non-finite (NaN/Inf) generator and state entries on every path:
  `validate_square_matrix` and the control-problem state validation now
  require finite entries, and the Rust marshalling screens non-finite
  drifts/operators/states so those inputs fall back to Python and raise
  `ValueError` instead of the accelerator silently returning NaN (the pure
  eigh path previously surfaced this as a `LinAlgError`).
- Make the Rust fidelity kernel bitwise reproducible: per-member values are
  now collected in member order and reduced serially instead of a rayon
  parallel `f64` sum whose association order depends on work-stealing,
  matching the gradient kernel's ordered accumulation.
- Fix penalty accounting in the public ensemble API: `ensemble_fidelity`,
  `ensemble_gradient`, and `ensemble_xy_and_gradient` now strip
  `cp.penalties` before member evaluation and apply the penalty exactly once
  to the ensemble mean. Previously the Rust fast paths ignored penalties
  entirely while the pure-Python member loop subtracted them, so the same
  call returned results differing by exactly the penalty term depending on
  whether the accelerator was enabled (and `ensemble_gradient`, which has no
  Rust path, disagreed with `ensemble_xy_and_gradient` in the same process).
  Frozen waveform entries are re-zeroed after the penalty gradient is
  subtracted, matching `grape_xy_and_gradient`. Found by a
  finite-difference gradient audit; both acceleration paths now agree to
  machine precision and match central finite differences.
- Fix four Rust/Python parity divergences found by adversarial differential
  audit (all empirically confirmed at 1e-7..1e-5 before the fix, at or below
  1e-11 after):
  - Unify the coherent-dynamics branch gate: `_has_hermitian_igenerators` now
    applies the same scale-relative 1e-12 tolerance to the same power-scaled
    matrices as the Rust `is_anti_hermitian_slice`, so both implementations
    always select the same propagator algorithm (previously an absolute
    threshold on the raw operators let the two sides classify near-threshold
    Hermitian defects differently, diverging up to 2.5e-6 in fidelity).
  - Evaluate the Daleckii-Krein divided difference in its cancellation-free
    sinc form on both sides, removing the degenerate-gap branch whose
    threshold-adjacent band amplified eigensolver round-off into gradient
    disagreements up to 3.5e-5.
  - Guard the native fast paths against inputs Python validation rejects
    (negative `pwr_levels`, non-finite waveforms), falling back so both
    paths raise the same `ValueError` instead of Rust silently returning.
  - Validate array finiteness in `propagate_bloch_ensemble` before dispatch,
    so infinite offsets/waveforms raise `ValueError` on both paths instead
    of raising in Python but returning NaN vectors from Rust.

## v0.4.0 - 2026-07-07

- Refactor sweep across the Python and Rust sources (net -400 lines): dedupe
  the GRAPE entry-point validation preamble, the `grape_xy` basis dispatch,
  the Hessian generator assembly, and the Rust eigenpropagator; unify
  checkpoint serialisation and waveform validation behind single authorities.
  Behavior verified equivalent against the pre-refactor tree (fixed-seed
  value/gradient/Hessian/fidelity/ensemble/IO comparisons, bit-identical on
  the pure Python path).
- Remove dead public surface: the unused `gradient_ascent` optimizer, the
  never-wired `print_iteration_table` diagnostics helper, and the Rust
  `grape_member_value_gradients_vectors` kernel with its Python wrapper.
  `run_grape` continues to offer `lbfgs` and `newton`.
- Consolidate the ten per-example Bruker shape writers into
  `optimalcontrol.io.export_bruker_shape` (byte-identical output; the shared
  writer rejects mismatched amplitude/phase lengths).
- Tighten `import_jcamp_dx`: files must carry `##CHANNELS` and
  `##$OPTIMALCONTROL_TIMES` (the layout-guessing fallbacks were untested and
  unreachable from `export_bruker` round trips).
- Restore the shape-mismatch `ValueError` in `final_fidelity` that the
  fidelity-dispatch cleanup briefly dropped, with a regression test.
- Fix plotting helpers to resolve the parent figure on any matplotlib
  version instead of requiring 3.10 for `get_figure(root=True)`.
- Make `mypy` actually check the package (the pinned `python_version = 3.10`
  aborted inside numpy stubs on Python 3.14) and fix the seven latent typing
  errors it revealed.

## v0.3.0 - 2026-07-02

- Speed up the GRAPE hot path roughly 2x end to end. The Rust kernels now
  statically specialize the common generator dimensions (2, 3, 4, 8, 16) so
  small-matrix eigendecompositions and propagations run without heap
  allocation, validate anti-Hermiticity once per ensemble member instead of
  once per time slice, and parallelize over time slices when a problem has
  fewer members than worker threads.
- Feed ensemble problems to the native kernels directly from the unexpanded
  `ControlProblem` (numpy broadcasting over the drift/power/offset axes),
  replacing the per-member `ControlProblem` materialization that previously
  dominated Python-side overhead in optimizer loops.
- Keep a general dense-`expm` fallback in the fidelity kernel for
  non-anti-Hermitian (dissipative) generators, and the pure NumPy/SciPy path
  via `OPTIMALCONTROL_DISABLE_RUST=1`.
- Ship the minimum-power and minimum-length REBURP-style methyl 180 example
  modules with their regression tests, cached waveforms, and Bruker shape
  exports (described under v0.2.0 but not previously committed).

## v0.2.0 - 2026-06-23

- Add a PyO3/Rust accelerator for coherent GRAPE fidelity and exact gradients.
- Parallelize offset and RF-power ensemble propagation with Rayon.
- Add native Bloch profile propagation used by the broadband pulse examples.
- Retain an opt-out NumPy/SciPy fallback via `OPTIMALCONTROL_DISABLE_RUST=1`.
- Add reproducible broadband GRAPE, ReBURP, phase-only inversion, methyl/water,
  HMQC artifact-suppression, and INEPT pulse-design examples.
- Add a minimum max-power REBURP-style methyl 180 example that maps the
  (peak-RF, duration) Pareto frontier and caches the 6.0 kHz / 2.60 ms knee
  (40 percent lower peak field than the 10 kHz siblings).
- Add the minimum-length companion at the opposite frontier end: 10 kHz /
  1.80 ms, the shortest passing smooth methyl 180.
- Thread an explicit `rf_max_hz` through the methyl/water evaluation and profile
  helpers so peak-field sweeps reuse the dense validator.
- Ship cached regression waveforms and Bruker shape exports for the new examples.

All notable changes to this project are recorded here.

## v0.1.0 - 2026-04-23

### Internal Milestones

- Analytical ROPE/CROP complete.
- GRAPE dense complete.
- Ensemble/penalty complete.
- Examples/docs complete.

### Quality Baseline

- `python3 -m pytest`: 154 passed on 2026-04-23.
