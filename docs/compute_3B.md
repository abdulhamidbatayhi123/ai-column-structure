# Paper 3B: compute plan

Revised 2026-11-08 for the Stage-1 design: two systems, a second isotherm, arms S-L, U+F+proj,
C+L, MUSCL-C and FNO, the regret endpoint, the sensitivity analyses and the redesigned pilot.
Earlier versions are in git history (ledger P3B-13).

## 0. Where it runs

- **Kaggle, primary** (free; the author's account, already used by Paper 2 through private
  datasets, kernels and a resumable queue):
  - CPU sessions (4 cores, much more RAM than the laptop) for reference data, arm C and, as
    implemented (plan 4, 2026-11-09), every training run: each kernel runs one cell on 4 threads
    with resumable checkpoints against the 12-hour session limit;
  - GPU sessions are not used. The earlier plan put the decoder-gradient arms (S, S-L, S−M, S−Π,
    U+F) on GPU; the code runs in float64 throughout (the projection's 10⁻⁸ rank tolerance is
    below float32 resolution), where consumer GPUs gain little, so the pilot measures their CPU
    cost and the ceiling of Section 3 governs.

  At most 5 concurrent CPU sessions.
- **The laptop, secondary:** i7-1255U, 15.7 GB RAM, of which other sessions often leave under
  1 GB free (0.3 GB on 2026-11-08). It runs only small jobs, checks and analysis, and never a
  heavy job while other sessions hold the RAM.

Training never memory-maps the full data. Each run loads its own training windows into a
compact in-RAM array: a full train pool of one system at float32 is about 0.6 GB.

## 1. Measured, and what is still unknown

Measured on Kaggle CPU, one thread per trajectory, two cycles at the centre and the fastest corner
of each training box (Task 10, `results/timing_reference.json`):

| quantity | value | source |
|---|---|---|
| reference, system B, 512 to 2048 cells | 0.3 to 1.5 CPU-s per cycle | `results/timing_reference.json` |
| reference, system A (MOF-303, Al-fumarate), finite-difference Jacobian, 2048 cells | 24 to 30 CPU-s per cycle in 6 of 7 records (one first cycle 54 s) | same |
| the same, MOF-303 at the box centre | stalled: 1024 cells cycle 1 took 3,753 CPU-s (642,420 evaluations), 2048 cells gave no result in 11 h | same, and `verify/stall_diagnostic.py` |
| **reference, system A, exact Jacobian (the fix), 2048 cells** | **18 to 26 CPU-s per cycle, mean 22.7, in all 8 records (both materials, centre and corner, 2 cycles); the formerly stalled point 25 and 18 s; 1,600 to 2,450 evaluations per cycle** | `results/timing_reference.json` (kernel p3b-timing-a2, kit d222a54) |
| grid convergence, outlet change relative to its swing | about 1e-5 from 512 to 1024 cells, 3e-6 to 1e-5 from 1024 to 2048 (A); 3e-5 (B); Paper 1's gate is 2 % | `results/timing_reference.json` |
| the Paper 1 limit at 2048 cells | c 1.8e-9, q 8.9e-9, T 1.8e-7 K, all within their bounds | `verify/results_v1_2048.json` |
| structured-arm block of 2560 dynamics evaluations | 4.6 s (unstructured 0.42 s), laptop CPU, 4 threads | 2026-10-12 benchmark |

**The arms' cost, measured on Kaggle (2026-11-10).** Kernel p3b-time-arms3, kit fcc5f73, after the
speed-up below (`results/timing_arms.json`; before it, kernel p3b-time-arms at kit 9940214,
`results/timing_arms_pre_speedup.json`). At 128 stored cells, 200 snapshots per cycle and d = 16,
seconds per training iteration (8 windows × 20 snapshot intervals), 10 timed iterations, none
skipped, one thread:

| arm | h = 1 | h = 2 | h = 2 before the speed-up | × U (h = 1) |
|---|---|---|---|---|
| U | 0.080 | 0.149 | 0.151 | 1 |
| U+F | 1.13 | 2.39 | 2.99 | 14 |
| P | 0.38 | 0.77 | 1.11 | 5 |
| S | 1.55 | 3.19 | 4.69 | 19 |
| S-L | 2.08 | 3.84 | 5.65 | 26 |
| S−M | 1.63 | 3.00 | 4.53 | 20 |
| S−Π | 1.67 | 3.34 | 5.07 | 21 |
| FNO | 0.34 | 0.33 | 0.36 | 4 |

- **Threads.** Four threads are no faster than one (the tensors are small), so each run uses one
  thread.
- **Jobs per session** (`results/timing_concurrency_batch.json`). A session's 4 virtual cores behave like
  about two physical ones: n one-thread runs at once give 1.55 × (n = 2) and 2.08 × (n = 4) the
  throughput of one run for S, 1.91 × and 1.99 × for U, but each run takes 1.3 × and 1.9 × longer.
  Four runs per session are the most throughput; an S run at h = 2 and 8,000 iterations then takes
  about 14 h, so it resumes across sessions from its checkpoints.
- **h.** At h = 1, S's rollout fails at the start-up interval, as on the laptop; at h = 2 it does not.
- **Batched evaluation.** S's rollout step for 48 trajectories at once takes 0.19 s per snapshot
  interval at h = 2, against 0.075 s for one: 19 × the throughput. The evaluation and the pilot's
  validation rollouts therefore batch 48 trajectories per tensor (`rollouts` and `rollout_batch` in
  `p3b/eval/rollout.py`, 2026-11-10, as PREREG Section 5 says), each trajectory's result as if rolled out
  alone (`tests/test_eval_rollout_batch.py`). The pre-pilot evaluation line was 74 hours batched,
  against about 1,440 one trajectory at a time, at h = 2 (42 and 1,021 at h = 1).

*(2026-11-10, before C+L was timed; superseded by Section 2.)* `scripts/budget.py` turned these into hours. Training at 8,000 iterations came to **381 CPU-hours at
h = 1 and 756 at h = 2** (one run alone on a session), against 298 budgeted in Section 2. The
budgeted total of about 620 hours becomes about 650 at h = 1 and about 1,060 at h = 2, with the
batched evaluation, the pilot scaled alike and C+L at its budgeted 1 hour per run (not timed). At
h = 2 the whole reduction order of Section 3 saves about 204 hours of training, which leaves about
860, still above the 700-hour ceiling. In wall time, 5 sessions with 4 runs each do about 10 runs'
worth of work at once, so 1,060 hours take about 4 to 5 days of Kaggle time plus queueing.

**C+L, timed (2026-11-11).** C+L had not been timed, and it was far from its 1-hour budget. In the
pilot's K piece it took about 146 s per trajectory-cycle at K = 1 (local, one thread), and a training run
would have taken about 230 hours. The solver was made faster without changing its scheme or its
tolerances (commit 212ba17; converged values agree with full Newton to the Newton tolerance amplified by
the conditioning of I - hJ, and since the T8 review a chord solve that fails is retried with full Newton,
so the failures are full Newton's):
- the Jacobian by vectorised reverse mode;
- modified Newton;
- trajectories and training windows integrated together in one Newton solve.

On Kaggle (one thread, `results/timing_cplusl_eval.json`), 16 MOF-303 trajectories over 2 cycles take
39.7 s at K = 1 and 140 s at K = 8, that is 1.2 and 4.4 s per trajectory-cycle. Evaluation is now a
small item, and the pilot's K piece fits one session.

Training is the costly part. One iteration is 8 windows of 20 implicit steps with the learned multipliers
in the graph. At 212ba17 it took 15.0 s at K = 1 and 17.8 s at K = 2 on Kaggle (32 pilot trajectories,
one thread; `results/timing_cplusl_train_212ba17.json`), that is 33 to 40 hours per 8,000-iteration
run. A profile showed Newton's Jacobian as 88 % of it: with MLP multipliers the vectorised 96-cotangent
pass costs about 0.5 s. Three more changes, numerics again unchanged, take a local iteration from 51 s to
about 14 s:
- the Jacobian from 9 reverse passes coloured by the three-cell stencil (exact);
- the multiplier networks evaluated once per right-hand side;
- Newton started from the previous interval's factorised Jacobian.

Re-timed on Kaggle at 9dc6103 (`results/timing_cplusl_train.json`, same set-up): **2.7 s per iteration
at K = 1, 8.1 s at K = 4**. The pre-R1 pilot stage set K = 4 (its stage file has since been removed as
stale; the rerun pilot sets K again), so a C+L run of 8,000 iterations takes about 18 hours, two Kaggle
sessions (the cells resume across sessions). The six C+L cells
take about 108 hours, against 6 in the pre-pilot budget. That excess enters the ceiling decision.

**The speed-up (commit 638d3bc).** A profile of S's iteration showed three repeated computations:
- the isotherm evaluated separately for E^, N^ and S^;
- the projected step decoding again the four RK4 stages that the dynamics had just evaluated;
- a second Jacobian at the point where the projection had converged.

Removing them leaves the arithmetic unchanged (forward results bit for bit, parameter gradients to
2 × 10⁻¹⁶, `tests/test_s_speed_refactor.py`). On Kaggle it cut S's iteration by 32 to 33 % and the
other structured arms' by 22 to 34 %.

**Pilot layout (2026-11-10; timings corrected 2026-11-16, T8 review RS-9).** One piece per kernel on one
thread (autoencoders on four). The longest latent piece is S-L's learning curve: 16,000 iterations at
h = 1, about 9.2 hours at 2.08 s per iteration measured at d = 16 (`results/timing_arms.json`; the pilot's
working d of 64 has not been timed and costs more), plus 16 batched validations. C+L is longer: at the
re-timed 8.1 s per iteration (K = 4, above) its curve to 16,000 iterations takes about 36 hours, four
Kaggle sessions, and its learning-rate sweep (3 x 2,000 iterations) about 13.5 hours, two sessions. Kaggle
sessions end at 12 hours, so every lr-, curve-, s-, two- and pcq- piece checkpoints after 11 hours and the
queue continues it (below).

**Resuming across sessions (2026-11-10).** Confirmatory runs at 4 per session (S about 14 hours at h = 2)
need it. A cell still training after `--hours` (default 11) checkpoints and writes `RESUME.json`
(`TrainConfig.deadline`, `train_cell`, `kaggle/train_chunk.py`). A kernel given that output as input
continues it with `--resume-from`, using the same autoencoder, to the same weights; CPU time accumulates
across sessions (`tests/test_resume_sessions.py`). `kaggle/run_queue.py` pushes the continuation kernel
(`<name>-r<n>`) while the RESUME.json progress advances, at most 10 times per job, and points every
dependent job in the same jobs file at the kernel that produced the expected output (on a restart it
finds that kernel among the downloaded continuations). Producers are tracked within one jobs file only,
so the queue refuses a dependency outside it, and `kaggle/train_jobs.py`'s evaluation file carries the
training and autoencoder jobs it depends on (finished ones are replayed, not pushed again). Evaluation
finds the weights under its kernel inputs and checks their SHA-256 against the training results file. A
continuation refuses to resume when the stage, kit commit, configuration, inputs or autoencoder differ
from the first session's (T8 review RS-1 to RS-5 and its fix review, `tests/test_t8_queue.py`,
`tests/test_t8_fix_review.py`). A download that fails (a 429, a timeout) with nothing written is
retried at the next poll and never counted against the kernel.
Kernels already run each of their commands as a separate process, so 4 runs per session is 4 commands
in one job.

**The ceiling (author's decision, 2026-11-12).** It is counted on Kaggle, where all the compute runs: a
hard ceiling of 1,300 Kaggle session hours (the unit PREREG Section 11 defines: per pushed kernel, the time stamp of the last line of its Kaggle log; a kernel without a readable log counts 12 hours), the measured need at h = 2 (about 1,160 with C+L)
plus about 10 % (PREREG Section 11, revision R2). It was set before the pilot's h, iteration count or
any error was known. On Kaggle CPU, which is free, the binding constraint is wall time (5 sessions at
once).

**The stall and its fix.** scipy's BDF estimates the Jacobian by finite differences. On the steep
MOF-303 isotherm that estimate failed as the front crossed the isotherm step, so the solver
crawled. Integral states and undershoots were ruled out. The reference simulators now pass the exact Jacobian:
it is computed from the torch right-hand sides (checked against numpy to 1e-12) by one vmapped
forward-mode pass over nine colour seeds, and stored sparse. Both Jacobians give the same stored
trajectory within the solver tolerance (`tests/test_exact_jacobian.py`). MUSCL-C keeps finite
differences on its five-point pattern.

**Data-cost decision** (pre-registration, Section 2): the contingency applies only if the
reference costs more than twice the budgeted 30 CPU-s per system A cycle. Measured with the exact
Jacobian on Kaggle, the largest system A cycle at 2048 cells took 26.1 CPU-s and the mean was
22.7 s, under the budget itself. **The contingency is not applied: N_z stays 2048 for system A and
1024 for system B, as pre-registered**, and the budget of Section 2 stands at 30 CPU-s per system A
cycle (`results/timing_reference.json`, key `data_cost_decision`). The reference is converged by a
wide margin at that grid (outlet changes of 2 to 10 × 10⁻⁶ from 1024 to 2048 cells against Paper
1's 2 % gate).

**Stale under R3; re-measurement (2026-11-30).** The records above come from kernels at ccb5b67 and d222a54
(2026-11-09/10), before pre-freeze revision R3 changed system A's axial conduction and system B's exchange
coefficient, so they do not measure the reference that the study generates. PREREG Section 10 lists the timing at
512, 1024 and 2048 cells, grid convergence at N_z/2 and the data-cost contingency among the pilot's outputs. They are
re-measured under the current physics by the jobs of `kaggle/timing_jobs.py` (`kaggle/jobs_timing_r3.json`: A
MOF-303 and Al-fumarate at 512, 1024 and 2048 cells, B at 256 to 2048, centre and fast corner, one idle one-thread
kernel each, pinned environment), merged by `scripts/merge_timing.py`. The merge recomputes `data_cost_decision` by
the registered rule, read as in its docstring: the budget is 30 CPU-s per system A cycle, the trigger is more than
twice the budget, and each further step applies while the budget is still exceeded. Every record carries its commit
and the reference-physics tag `physics` (`p3b.provenance.REFERENCE_PHYSICS`, "R3"). The merge and the reference gate
(`scripts/check_reference_gate.py`, grid_convergence) refuse a record or file without the current tag, so the
committed pre-R3 file fails grid_convergence until the R3 file replaces it. The numbers in this section are
superseded when that file is merged.

## 2. Budget (re-derived 2026-11-16, revised 2026-11-17 and 2026-12-07 (h per key, R8) by `scripts/budget.py`; T8 DOC-2, DOC-7, R1-6)

Every number in this section is printed by `python scripts/budget.py`, whose output is kept in
`results/budget_output.txt`.

**The inputs**, measured on Kaggle on one thread by kernel p3b-timing-ceiling-59499f9
(`results/timing_ceiling.json`; script `scripts/time_ceiling.py`, kernel `results/timing_ceiling_kernel.py`):
- latent training per iteration at d = 64, and each arm's batched rollout step;
- arm C on 16 to 128 cells and MUSCL-C on 32 and 64, CPU seconds per cycle;
- the reference after R3 at 2048 (A) and 1024 (B) cells;
- one full-data autoencoder epoch, at balance weight 1 (R1) and 0.

Other inputs:
- C+L comes from `results/timing_cplusl_train.json` and `results/timing_cplusl_eval.json`, at K = 1 or 4.
  The pilot sets K, and an unmeasured K is refused.
- d = 64 is the largest d of the gate's grid, so the latent training costs are upper bounds for the
  study's d.
- The reference cost per cycle is the slower of the R3 probe (one point per key) and the earlier
  exact-Jacobian records (`results/timing_reference.json`).

**The job list.** The need is the sum over the study's actual jobs, the ones `kaggle/train_jobs.py` makes:
- **Reference data:** the confirmatory sets, in chunks of at most 11 hours. The pilot sets are made
  before the freeze and are not counted.
- **Autoencoders:**
  - one per (system, material, size, seed) of the learned cells: 35;
  - the full-data MLP gate wave: 65;
  - the sensitivities' autoencoders: 9, of which R1's 3 use plain MSE.
- **Training:** one job per design cell and descriptive-sensitivity cell (190), with its validation sets
  scored at the end of the job.
- **Test sets:** one evaluation job per cell and existing test set. The long test is scored everywhere;
  OOD on A-primary only.
  - Each arm is scored at its own batched step.
  - The 36 projected evaluations (U+proj for U at A-primary full and 32, U+F+proj for every U+F) are
    scored at S's step. FNO is also scored at S's step, because the probe could not drive it.
- **The decoder-only floor** (R1; registered, never removed). Until its own cost is measured, it is
  priced as one projected batched rollout of the long test and OOD sets per A-primary study autoencoder,
  at S's step. These are the floor jobs `kaggle/train_jobs.py` adds to the evaluation phase (one per A-primary
  study autoencoder and test set, `kaggle/train_chunk.py --floor`, `p3b.train.cells.floor_cell`).
- **H6:** per scenario:
  - each latent model's search (180 designs, batched), C's search, and each C+L seed's search, run to
    the cyclic steady state (13 cycles, an assumption until the pilot gives the cycle);
  - the reference checks of the 20 Sobol points and the arms' optima.

**Session hours** are the ceiling's unit (Section 3). Each Kaggle session pays a start-up of 300 s. This
is a typical estimate: the first log lines of downloaded kernels came at 141 to 317 s, which includes
start-up and the first work. The offline install of the pinned environment (PREREG 11, `p3b/envcheck.py`)
fits inside it: in the first pinned kernel (p3b-pilot-data-amof-303-r3-bca4ed-e1caa, 2026-11-23) the
install's own output came 48 s into the session, container start included.

**The implemented layout: one-thread jobs, four per session** (`kaggle/run_queue.py` `pack_jobs`;
`kaggle/train_jobs.py` sets threads 1 and pack 4). The pricing:
- Jobs are packed four to a kernel per stage, in order.
- A kernel lasts as long as its slowest member. Each member is slowed 2.03 × by the other three (the
  larger of U's and S's measured slowdown with four jobs, `results/timing_concurrency_batch.json`;
  measured on d = 16 training only).
- Past 11 hours of work, a kernel continues in a further session (the queue continues only the
  unfinished members).

The alternative, one job per session, prices latent training at the measured four-thread cost
(`results/timing_arms.json`, d = 16). At h = 2 that cost is 0.97 to 1.13 × the one-thread cost. The
h = 1 four-thread figures (up to 9 ×) look like warm-up outliers, so the alternative is quoted at h = 2
only.

**h per key (R8 ruling item 4, 2026-12-04; r8 branch 57f35cc).** `scripts/budget.py` takes h as one integer or as a
step count per key. Each cell is priced at its key's h. The decoder-only floor and H6 are priced at A-primary's h. The
structured arms' (S, S-L, S-M, S-Pi; U-long at S's) training at h = 4 does not follow the linear model. It uses the
measured ratio from the r8 diagnostic (`results/r8_diag/out/train_diag.json`: S at h = 2 took 100.3 min, at h = 4
250.2 min; h4/h2 = 2.495, 1.24 × the linear model's 2.012). That ratio was measured for S and is carried over to S-L,
S-M and S-Pi. Every other arm's training, and every rollout step, stays linear in h.

Hours at 8,000 iterations, K = 4 (840 jobs):

| block | all keys at h = 2 | A-primary at 4, others at 2 | A keys at 4, B at 2 | all keys at h = 4 |
|---|---|---|---|---|
| reference data (confirmatory sets) | 77.6 | 77.6 | 77.6 | 77.6 |
| autoencoders | 60.1 | 60.1 | 60.1 | 60.1 |
| training, latent arms | 956.3 | 1,790.4 | 1,927.0 | 2,216.8 |
| evaluation, latent arms | 173.2 | 288.1 | 305.8 | 340.6 |
| evaluation, solver arms | 70.5 | 70.5 | 70.5 | 70.5 |
| training, C+L | 108.2 | 108.2 | 108.2 | 108.2 |
| decoder-only floor | 14.3 | 28.0 | 28.0 | 28.0 |
| cost measurement | 26.4 | 34.2 | 37.0 | 40.7 |
| H6 searches and reference checks | 121.3 | 151.0 | 151.0 | 151.0 |
| **total, one-run CPU hours** | **1,607.9** | **2,608.1** | **2,765.2** | **3,093.5** |
| **session hours, packed four per session (implemented)** | **1,073.2** | **1,723.0** | **1,807.4** | **1,936.4** |
| the same, core after every reduction step | 866.2 | 1,290.1 | 1,388.0 | 1,459.2 |
| session hours, one job per session (alternative) | 1,771.5 | 2,865.9 | 3,037.2 | 3,398.2 |
| the same, core after every reduction step | 1,393.1 | 2,128.8 | 2,300.1 | 2,552.7 |
| H3a ladder re-evaluation (contingency, packed; not in the need) | 715.9 | 1,239.9 | 1,302.0 | 1,414.8 |

The packed layout uses 229 kernels and 272 to 348 sessions. At K = 1 the packed cores are 809.5, 1,233.3, 1,331.3 and
1,402.5 session hours (needs 1,016.5, 1,666.3, 1,750.7, 1,879.7). A conv gate wave, needed only if no MLP d passes,
would add about 229 hours of work. It is not in the totals.

**Against the ceiling (1,300 session hours) and the freeze limit (1,170, a 10 % margin, Section 3), as implemented:**
- **All keys at h = 2:** core 866.2 at K = 4 (809.5 at K = 1), 303.8 under the freeze limit. The only scenario that fits.
- **A-primary at h = 4, the others at 2:** core 1,290.1 at K = 4 (1,233.3 at K = 1), over the freeze limit by 120.1
  (63.3). A-primary carries most of the cells, the floor, H6 and the cost jobs, so most of the h = 4 cost comes from it alone.
- **Both A keys at 4:** core 1,388.0 (1,331.3). **All keys at 4:** core 1,459.2 (1,402.5). Both are over the ceiling itself.
- The ladder re-evaluation is a contingency. Added to the core, it exceeds the ceiling in every scenario (all at 2:
  866.2 + 560.4 = 1,426.6). It is paid through the reduction order and stops at the ceiling (R6 item 29).

So if the pilot needs h = 4 at A-primary (the structured arms do not train at h = 2: r8 diagnostic), the design is
revised before the freeze (PREREG 11). The revision is either a registered design reduction, or a registered change of
the compute platform that raises the ceiling (same pinned environment; cost measurements stay on Kaggle).

With one job per session, no scenario fits 1,300.

The pre-pilot table this section replaces (about 620 CPU-equivalent hours, 2026-11-08) is in git history.

## 3. Ceiling and reduction order

Ceiling: **1,300 Kaggle session hours** (700 CPU-equivalent hours before revision R2, 2026-11-12).
The running total counts, for every kernel version pushed from the freeze on (failed, timed-out and
cancelled kernels and continuations included), the last time stamp of its Kaggle log; a pushed kernel
without a readable log counts 12 hours (pre-registration, Section 11; `scripts/ceiling_ledger.py`). Past
it, these are removed in order, all secondary or descriptive (`p3b.train.cells.ceiling_status` gives the
steps):
1. the degraded-data sensitivity;
2. U-long;
3. S−Π;
4. the latent-dimension sensitivity;
5. the autoencoder-loss sensitivity (R1);
6. MUSCL-C;
7. the learning-curve sizes 16 and 128 drop to 2 seeds (size 64 is kept);
8. the System B S-L arm.

The decoder-only floor (R1) costs no training and is never removed.

Never reduced: the primary arms, the 5 seeds of every primary contrast, the 48-trajectory
test sets, the second isotherm, and System B's U, U+F, U+F+proj and S.

If the core alone exceeds the ceiling (T8 DOC-3): at the freeze, the projected need with every step
applied must fit with a margin of 10 % of the ceiling, or the design is revised before the freeze; after
the freeze, the core completes and the excess is reported as a deviation (pre-registration, Section 11).

## 4. Organisation

- **Run layout.** One-thread jobs packed four per Kaggle session (`kaggle/run_queue.py` `pack_jobs`,
  Section 2). One queue per block on Kaggle, after the Paper 2 pattern: a private dataset
  with the code at the frozen commit, kernels per block, and a resumable downloader that
  writes each result file with the frozen commit hash.
- **Local jobs.** They check for at least 1.5 GB of free RAM before starting, and wait
  otherwise.
- **Pilot first.** The pilot runs first and measures every per-run cost. The table above is
  then replaced by measured values before the freeze.
