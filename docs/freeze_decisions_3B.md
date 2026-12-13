# Paper 3B: decisions for the author before the freeze

Updated 2026-11-16 (R1 wording after the pre-freeze review T8). Each item says what is decided, the evidence, the options and when it must be
decided. Numbers are from the files named.

## Decisions taken (author, 2026-11-12; "quality over everything")

| item | decision | done |
|---|---|---|
| 1b decoder loss | (b) MSE + 1 × the gate's balance errors² for every autoencoder | `p3b.latent.autoencoder.fit_autoencoder`, `BALANCE_WEIGHT`; PREREG revision R1 |
| 2 ceiling | counted on Kaggle: 1,300 Kaggle session hours, as PREREG Section 11 defines them (measured need at h = 2 about 1,160 plus about 10 %) | `p3b.train.cells.CEILING_H`; PREREG Section 11, revision R2 |
| 1 δ and h_v | (b) the physically right values, set from the primary sources: δ for the one-temperature system A, h_v(v) for B | pending the full texts (requested from the author through the YTÜ library); PREREG revision R3. The pilot data and the pilot phases are then redone. Phase 1 was stopped on 2026-11-12. |

## 1. Axial conduction δ (system A) and the exchange coefficient h_v (system B): needed before the pilot results are used

**What.** PREREG Section 2 sets system A's axial conductivity `k_z = 0.10 + δ ρ_g C_pg v d_p`, with
δ = 0.5 "to be verified in the full text". System B's fluid conduction uses δ = 0.5 too, with a
constant h_v = 2 × 10⁴ W m⁻³ K⁻¹ and rock d_p = 5 cm "to be verified against h_v".

**Evidence** (Claude Science T7, hub message 20261108-1955; read through secondary sources only):
- System B: δ = 0.5 is right (Wakao and Kaguei, fluid phase, Re > 0.8; the design has Re 11 to 248).
- System A, a one-temperature model, needs the one-phase value 0.7 to 0.8 (Yagi et al. 1960), since it
  must also carry the fluid-particle resistance. T7 proposes δ = 0.75.
- d_p = 5 cm is consistent with h_v = 2 × 10⁴. h_v varies 2- to 3-fold with v, so T7 proposes h_v(v)
  per trajectory from the Nusselt correlation. This keeps the structure: the model is
  positive-semidefinite for any h_v ≥ 0.

T7 asks that both primary sources (Yagi, Kunii and Wakao 1960; Wakao and Kaguei 1982) be read before
δ is frozen.

Live check (2026-11-10). The record is confirmed: Yagi, Kunii and Wakao, "Studies on axial effective
thermal conductivities in packed beds", AIChE J. 6(4), 543–546 (1960), doi:10.1002/aic.690060407. Its
abstract reports that the axial conductivity rises with air flow more steeply than the radial one and
that the two coincide as Re → 0. The abstract gives no coefficient, and the full text is paywalled
(Wiley), so 0.7 to 0.8 is not yet verified. A review notes that published correlations for the axial
conductivity differ by up to an order of magnitude. The full text (YTÜ library) settles it.

**Why now.** Both values enter the reference data. The 64 pilot trajectories (2026-11-10) were
generated with δ = 0.5 and a constant h_v. The pilot's thresholds are per system and material (τ_ref, the violation
thresholds, κ, the defect bound) and come from these data. If δ or h_v changes:
- the pilot data is regenerated: 9 Kaggle kernels, half a day to a day;
- the pilot phases rerun on the new data.

If they stay, nothing is redone.

**Options.** (a) Keep δ = 0.5 and a constant h_v. State that system A's conductivity is
the fluid-phase value, a lower bound for a one-temperature model. (b) δ = 0.75 for A and h_v(v) for B,
as T7 proposes, after the primary sources; regenerate the pilot data.

## 1b. The decoder gate's balance criterion is at risk: needed at the freeze (added 2026-11-11)

**What.** PREREG 5.1 requires the full-data autoencoders to reconstruct the water inventory and the
energy to within 1 % of the cycle's release (|N̂ − N| ≤ 0.01 W_ref, taken as the maximum over every
validation snapshot). If no d passes, with the MLP or the conv decoder, the system is "not testable"
(PREREG 4), and H1 to H5 cannot be answered for it.

**Evidence (pilot data only; no arm trained; `results/decoder_diag/decoder_diag.json`).**
For MOF-303 (32 training trajectories), the field error passes (nRMSE 0.009 to 0.016 against 0.02),
but the balance errors are 5 to 20 times the threshold (N 0.07 to 0.20, E 0.05 to 0.12). Training five
times longer (300 epochs) lowers the field error and raises the balance error, and the conv decoder
is no better. A plain reconstruction loss does not target the conserved totals. For Al-fumarate and B
the pilot has only 6 training trajectories and the networks overfit. The 256-trajectory study set will
help there, but there is no sign it fixes MOF-303's balance error.

**Second diagnostic** (`results/decoder_diag/decoder_diag2.json`; MOF-303, d = 32, the 16
long validation trajectories):

| training trajectories | loss | field | outlet c | balance N (max) | balance E (max) | N, 90th pct | snapshots with N > 0.01 |
|---|---|---|---|---|---|---|---|
| 8 | MSE | 0.044 | 0.067 | 0.251 | 0.156 | 0.040 | 59 % |
| 16 | MSE | 0.023 | 0.036 | 0.175 | 0.106 | 0.031 | 37 % |
| 32 | MSE | 0.014 | 0.024 | 0.117 | 0.068 | 0.010 | 10 % |
| 32 | MSE + 0.1 × balance² | 0.015 | 0.023 | 0.086 | 0.055 | 0.008 | 7 % |
| 32 | MSE + 1 × balance² | 0.018 | 0.024 | 0.047 | 0.028 | 0.007 | 6 % |

- The maximum falls with data roughly as n^−0.55. Extrapolated to the study's 256 trajectories with
  plain MSE it is about 0.04: still four times the threshold. This is an extrapolation, not a measurement.
- The maximum is phase-locked. From cycle 8 on the per-cycle maximum repeats to four digits (0.1118;
  the file stores no location per cycle), so it is a systematic reconstruction bias of the cyclic
  steady state, not noise. The global maximum (0.1169) lies at cycle index 3, before the cyclic steady state. Taking the maximum over 60 cycles therefore adds little over one cycle.
- The balance term at λ = 1 halves both balance errors at a small cost in field error (0.014 to 0.018,
  still under 0.02). For B it brings the energy balance under the threshold (0.0125 to 0.0064). B then
  fails only on the outlet temperature (0.022 against 0.02).
- The outlet concentration of MOF-303 (0.024 at 32 trajectories) also fails at pilot size; it is not
  helped by the balance term.
- Al-fumarate (6 trajectories) overfits under every loss: the pilot cannot inform it.

**Third diagnostic** (`results/decoder_diag/decoder_diag3.json`; MOF-303 at 32 trajectories unless stated):

| loss | d | field | outlet c | balance N | balance E |
|---|---|---|---|---|---|
| MSE + 1 × balance² (diag2) | 32 | 0.018 | 0.024 | 0.047 | 0.028 |
| MSE + 3 × balance² | 32 | 0.021 | 0.028 | 0.081 | 0.055 |
| MSE + 10 × balance² | 32 | 0.027 | 0.031 | 0.067 | 0.043 |
| MSE + 30 × balance² | 32 | 0.037 | 0.039 | 0.106 | 0.062 |
| MSE + 3 × balance² | 64 | 0.021 | 0.026 | 0.060 | 0.030 |

- A larger weight does not help. Above λ = 1 the field error passes 0.02 and the balance errors do not fall
  further (one seed each, so the order among λ = 3, 10 and 30 is not reliable). d = 64 does not change this.
- With λ = 1 the balance error falls faster with data than with plain MSE: balance N 0.339, 0.131 and 0.047 at
  8, 16 and 32 trajectories (about n^−1.4, against n^−0.55 for MSE). Extrapolated to 256 trajectories that is
  about 0.003, under the gate. This rests on three points and one seed: it is a reason for hope, not evidence.
- B (6 trajectories): λ = 10 gives balance E 0.0045 and outlet T 0.021, against the threshold 0.02.

**R3 pilot, phase 0 (2026-11-23; MLP gate at d = 32, λ = 1).** MOF-303: field 0.017, outlet c 0.024,
balance N 0.049, balance E 0.032; no d in the grid passes with either decoder. This repeats the second
diagnostic (0.018, 0.024, 0.047, 0.028) under the R3 physics. B passes at d = 32 only (outlet T 0.0198).
Al-fumarate (6 trajectories) fails every criterion, as before. The same phase run under torch 2.11.0 (the
Kaggle image) and 2.12.0 (the pinned environment, PREREG 11) agrees to 3 or 4 digits on every gate value.

**The pilot no longer stops on this.** The pilot gate is a risk report (PREREG 10). d is set at full data
by `scripts/decoder_choice.py` (PREREG 4, 5.1).

**Options.** (a) Keep the gate and the loss as registered, and accept a real chance of "not testable".
(b) Pre-freeze revision: train the autoencoder on MSE + λ × (the gate's own balance errors)² with λ
fixed before the freeze, so the decoder is trained for what the gate checks. This is blind to the arms,
and every arm shares the autoencoder. (c) Relax the criterion (for example an RMS over snapshots instead of
the maximum). This is not recommended: it changes the test after seeing the pilot. Recommended: (b) with λ = 1.
Before diag3 I wrote down a rule (the largest λ in {1, 3, 10, 30} whose MOF-303 field error stays at or
below 0.015). It selects none, because λ = 1 already gives 0.018. λ = 1 is proposed instead. Of the tested weights
(0.1, 1, 3, 10, 30), only 0.1 and 1 keep the field error under the gate's 0.02 (not the rule's 0.015) and
lower both balance errors; 1 lowers them more (N 0.117 to 0.047 against 0.086; E 0.068 to 0.028 against
0.055). Its learning curve, the only one run with a balance term, falls faster than plain MSE's. λ was
tuned on the MLP and is untested on the conv fallback. This choice was made after seeing pilot-data diagnostics (no arm trained or
evaluated), and the change log must say so. Even with (b), MOF-303 may be "not testable" at the registered
thresholds, and the paper must be ready to report that honestly.

## 1c. System B's outlet channels and the floor of τ_S (R4, 2026-11-23)

**What.** The R3 pilot's phase 0 (pinned environment, kernels `*-r3-bca4ed-e1caa`) gave τ_S = 0 (MOF-303),
2.70 (Al-fumarate) and 8,661 (B). τ_S is 10 × the 99.9th percentile of the negative values (intervals with negative production only) of the model-style
entropy production on the stored pilot data (`p3b/pilot/rules.py`, `p3b/pilot/runs.py::reference_noise`).

**Diagnosis** (every pilot file, train and validation, model-style trapezoid residuals per snapshot interval;
switch intervals = the last interval of each half-cycle; no arm involved):

| key | residual | 99.9th pct of abs, all | same, switch intervals left out | top 0.1 % on switch intervals | negatives (on switch) | minimum off switch |
|---|---|---|---|---|---|---|
| B | E | 255,000 | 280.5 | 100 % | 59,238 (472) | -401 |
| B | S | 769.8 | 69.9 | 100 % | 472 (472) | +1.60 |
| A, MOF-303 | S | 4.00 | 4.03 | 0 % | 161 (5) | -0.87 |
| A, Al-fumarate | S | 3.15 | 3.15 | 0 % | 119 (0) | -0.27 |
| A, MOF-303 | E | 339 | 339 | 0 % | | -897 |

- B reverses its flow at each half-cycle. The outlet channel is the temperature at the current outflow end, so
  it changes end across the reversal interval (in the first B training file the stored outlet goes from
  322.0 K to 294.8 K, the temperature of the other end). A residual over that interval mixes the old direction's inputs with the new end's
  outlet. Every negative entropy residual of B, and the whole top 0.1 % of its energy residual, are these
  intervals. As registered, B's energy threshold was set by this artifact (about 900 times too loose), and
  τ_S = 8,661 against a median production of 12.8 made B's entropy check empty.
- A has no reversal. Its negative residuals lie inside smooth segments, near the ends of the half-cycles (the
  breakthrough fronts): quadrature noise of the model-style functional, which τ_S exists to absorb.
  MOF-303's piece used the 16 long validation trajectories, which have none, hence τ_S = 0; the negatives
  above are in the 6-cycle training files.
- With τ_S = 0, S's regularised projection, which leaves a positive deficit δκ/(|P∇Ŝ|² + κ) whenever it acts
  (formulation 5.3), would count every corrected step as a violation, and the pilot's h check could not pass.

**Decision (R4; PREREG Sections 4, 5 and 12).**
1. B's outlet is carried as both end temperatures, the stored fine-cell T_f at z = 0 and z = L (`ends`,
   float64, continuous in time); every port and metric takes the outflow end by the flow direction
   (`p3b/latent/data.py::layout`, `outflow_temperature`; `StorePhysics.ports`; `release`; `decoder_gate`). At
   every snapshot the end chosen by its own direction is the old stored outlet (to float32 rounding), so the
   registered outlet metrics are unchanged. No data are regenerated.
2. τ_S = max(10 × the 99.9th percentile of the negative values, 10 × rtol × the median entropy turnover
   rate), the floor τ_ref already has. It only prevents an exact 0; it does not make S's h check easier.

The same diagnosis with both end temperatures (`results/r4_diag/after_two_end_outlet.json`; script
`results/r4_diag/residual_positions.py`, before: `before_single_outlet.json`):

| key | residual | 99.9th pct of abs, all | top 0.1 % on reversal intervals | negatives | minimum on reversal intervals |
|---|---|---|---|---|---|
| B | E | 280.5 | 0 % | 59,718 (signs of a two-sided residual) | -7.4 |
| B | S | 69.6 | 0 % | 0 | +1.58 |

A is unchanged (A never reverses).

**R4 pilot, phase 0 (2026-11-24; kernels `*-r4-56bc30-e1caa`, stage 0 in `results/pilot_stage.json`).** B with both
end channels: outlet T 0.005 to 0.008 (it was about 0.02 with one channel), balance E 0.012 for the MLP, and the conv
decoder passes at d = 16 (field 0.0055, outlet T 0.0071, balance E 0.0099); B's energy floor is 8.4 × 10⁻⁶ (it was 0.0021,
set by the artifact). τ_S: MOF-303 3.3 × 10⁻⁴ (the floor; 0.1 % of its median production), B 0.027 (the floor; 0.2 %),
Al-fumarate 2.70 (21 times its median production of 0.127). Al-fumarate's τ_S comes from 119 of 96,000 intervals with
negative production near the fronts, where the registered rule (10 × the 99.9th percentile of the negative values) gives
about 10 times the worst of them, so its entropy check is lenient. This is the rule as registered, on a replication
material, and the paper reports it; it is not changed after seeing the value. A is otherwise unchanged by R4.

**History.** The first form of R4 (commit c696e66) left B's reversal intervals out of the floors, τ_S and the
violation counts. An independent adversarial review the same day found that (i) the pilot's h check, the one place
τ_S is used before the freeze, was not masked; (ii) the RK4 rollouts' closing interval was padded as "not a
reversal"; and, decisively, (iii) the undefined outlet also drove S's port projection and P's penalty at every
reversal, which no exclusion can fix. The two-end outlet removes the cause, so nothing is left out. The review also
noted that the evidence was not reproducible from the repository: the script and both outputs are now in
`results/r4_diag/`.

## 1d. The pilot's step size before h is chosen (R5, 2026-11-25)

**What.** Stage 1 of the R4 pilot stopped by its own rule ("an arm finished none of its learning-rate runs"). Only
the finished-or-not status of each run was read, never a loss: S, S-L, S−M and S−Π finished none of their three
learning-rate runs, U+F one of three, P two of three, U, FNO and C+L all three.

**Diagnostic** (`results/r5_diag/`: kernel script and output; S on A-primary pilot data, 200 iterations at
learning rate 3 × 10⁻⁴, one seed; failure counts only):

| h (RK4 steps per snapshot interval) | iterations skipped of 200 (8 windows each) | validation rollouts failed of 16 | loss finite |
|---|---|---|---|
| 1 | 18 (above the 5 % limit) | 5 (projection SVD did not converge) | no |
| 2 | 0 | 0 | yes |
| 4 | 0 | 0 | yes |

The pilot trained everything at h = 1 before choosing h in phase 3 (`p3b/pilot/pieces.py`: the learning-rate
sweep, the curves and S's training in its own h-check piece), and measured the wall-clock per iteration at h = 1.

**Decision (R5; PREREG Sections 10 and 12).** Every pilot training run before h is chosen uses PILOT_H_STEPS = 2
(R2's sizing value), for every arm alike. The h check is unchanged (1, 2 and 4, registered rule). The wall-clock is
measured at each h of the grid and U-long uses A-primary's chosen h. Every phase is redone under r5 (the revision
enters every stage hash and kernel name); phase 0 reproduced every r4 value. Whether U+F's and P's unfinished runs at the larger learning rates
were divergences of the rate itself is not looked into: the rule picks among the finished runs.

**Amendment after T12 (2026-11-29; independent adversarial read of R5, hub `projects/ai-column-structure/REVIEW_T12_R5.md`).**
- C1: S is trained only at h = 2, so the h check asked whether an h = 2 model rolls out at k, not whether S trains
  at k; it could choose h = 1, where S cannot be trained. The grid is now {2, 4} (`pieces.H_STEPS_GRID`), for the h
  check and the wall-clock alike.
- M2: if the check chooses 4 for any key, `collect.stage(3)` stops and phases 1 to 3 are redone at 4 (PREREG 10).
- M3: PREREG 10's wording ("the largest of 1, 2 and 4 steps") read as the most steps; it now says the largest h,
  the fewer steps, as the code does (`choose_h_steps`, min of steps).
- M4: the wall-clock piece times each arm on its own and records {"failed": reason} for a failed (h, arm);
  `iterations_ulong_at` refuses a missing or failed entry at the chosen h.
- M5: the kit carried the r4 phase-1 autoencoders and a cell took the first copy found. The r5 MOF-303 s0
  autoencoder is bit-identical to r4's (SHA-256 42e208d5...); the collector now refuses a piece whose recorded
  autoencoder differs from the collected one (`load_piece(ae_hashes=...)`, `scripts/pilot_collect.py`), and a
  cell refuses two copies of its autoencoder with different contents (`cells._load_ae`).
- M6, m7: the phase-0 and "windows" wording corrected above and in PREREG 12.
- m12: the dead `rules.choose_h` (max of durations, the opposite meaning) removed.
- m8 (the diagnostic covered S on A-primary only, one seed) and m9 (the one-thread timing duplicates the main one
  when the job has one thread) are recorded as limits; m10: the budget prices every key at the largest chosen
  step count; m11: PREREG 4 now says 640 h dynamics evaluations per iteration.
## 1e. The analysis specification (R6, 2026-11-29)

**What.** Nothing assembled the confirmatory result files into the registered tests, words and headline. Writing that
code (`p3b/stats/analysis.py`, `scripts/analyse.py`, `tests/test_confirmatory_analysis.py`; synthetic worlds only: a
precise and a noisy null, S decisive in every system, a mixed world, gate failures, missing cells) listed 25 places
where PREREG Sections 5 to 8 leave a choice open, and one contradiction with the code (`cells.evaluate_cell` opened a
test set only after H3a passed, while rows 8b and 10b need test results with H3a = defect). Further gaps found on the
way: no writer for the reference-gate record, the batched throughput, H6's regrets, H3b's balance drift, RH_ads per
row, or the full decoder check on the OOD set; `words.consistency_h4` called a NOT TESTABLE verdict INCONSISTENT; and
`tests.tost` rejected at p < α while Holm rejects at p ≤ α.

**Decision (R6; PREREG Section 6, Analysis specification, items 1 to 29 (29: the ladder's retraining cost, about 1,334 one-run CPU hours at the first fix alone, is paid through the reduction order and stops the ladder at the ceiling); items 19 to 21 after the H6 driver and the record writers were built, items 22 to 28 after an independent adversarial read of R6: 7 major and 11 minor findings, all confirmed and fixed).** Each open choice is fixed there; the
choices follow the reading the PREREG text supports best and, where two readings were possible, the more conservative
one (one first choice was not, superiority without the margin; the independent read caught it and item 24 restores the
margin) (an untestable hypothesis keeps p = 1 and k; the coarse-solver claims are exclusive, the "unnecessary" claim
needing S not shown superior). New thresholds were set only where the PREREG named words without a rule: H3b's
words for ρ (0.3, the conventional lower bound of a moderate rank correlation, in the role 0.8 plays for a ratio).
Decided on synthetic results only, before any arm was evaluated; the pilot and its stage values are unaffected.

## 1f. Structured arms that diverge in the pilot (R8, 2026-12-04 and 2026-12-07; in registration)

**What.** Pilot r5 phase 1 stopped by its own rule: S, S-L and S-Pi finished none of their three learning-rate runs at
h = 2. The "linalg.svd failed to converge" errors are raised only on non-finite input. The defect is a diverged state
inside the projected step: route R1 is an RK4 stage, route R2 an undamped Gauss-Newton iterate (results/r8_diag). Under
the attribution patch, S, S-L and S-M train and roll out at h = 4 (at most 1 of 2,000 iterations skipped, 0 of 16
validation rollouts failed). S-Pi trains at h = 4 but 4 of 16 validation rollouts fail, through route R1
(results/r8_diag/confirm; captain decisions of 2026-12-04 and 2026-12-07). At the grid's two larger rates S-Pi at h = 4
does not train (kit 8ea3e89, undamped Gauss-Newton, 2,000 iterations; counts only): at 1e-3 (kernel c) 1,695
iterations were skipped (1,448 in an RK4 stage, 230 at Gauss-Newton iteration 0, 17 at iteration >= 1) and 16 of 16
validation rollouts failed; at 3e-3 (kernel d) 1,910 were skipped (1,433 RK4 stage, 449 iteration 0, 27 iteration >= 1,
1 at the tangent of the result) and 16 of 16 failed, all with non-finite states
(results/r8_diag/confirm/kc and kd). No rate of the grid is admissible for S-Pi on this evidence, so under part 2 it
would be lr_failed at 3e-4; the R8 kit (with (a')) decides it in the rerun.

**Decision, part 1 (captain ruling 2026-12-07, case 3c).** S-Pi stays in the registered arm set. It enters phases 1 to 3
under the same revision and h as every arm. Its stage-1 rollout failures are a registered pilot finding, reported with
counts and reasons, and its failed rollouts count as H3a defects (R7). There is no masking. S-Pi does not set h. The
discrete-gradient integrator stays rollout-only (the H3a ladder).

**Decision, part 2: the phase-1 learning-rate rule for failed runs, arm-uniform (sent for the captain's check before
the counts of the remaining O4 kernel are read).**
- A rate of the grid {3e-4, 1e-3, 3e-3} is admissible for an arm only if its 2,000-iteration run skipped at most 5 % of
  its iterations and none of its validation rollouts failed. This is the registered rule as coded: the validation
  loss is NaN if any rollout fails (`p3b/pilot/runs.py` `validation_loss`), and a checkpoint after more than 5 %
  skipped iterations is NaN (`train_curve`). Among the admissible rates, the arm takes the smallest validation loss,
  with ties going to the smaller rate (`p3b/pilot/rules.py` `choose_lr`, unchanged).
- If no rate is admissible for an arm, the arm takes the smallest rate of the grid, 3e-4. This is the same direction
  as the tie rule, and a fixed fallback like h = 4 and K = 8 in R7. The arm is reported as "lr_failed", with each
  rate's skipped-iteration count and failed-rollout count and reasons, and the pilot continues. (Recorded per
  checkpoint by the learning-rate and curve pieces, `lr_failures_<arm>.json` and `curve_failures_<arm>.json`,
  gathered into `lr_failures.json` and written by `scripts/pilot_rules.py` into `pilot_values.json` as
  `lr_failed_counts`, while `lr_failed` is also printed; counts and
  reasons only, never a loss.) This replaces the stop
  in `p3b/pilot/collect.py` stage 1. The fallback uses no loss and no count, so no observed value can choose it.
- Phase 2 (`choose_iterations`): an arm reported as lr_failed takes no part in the iteration rule. Its curve is
  reported as failure counts only, and the iterations are set by the other arms. For every other arm, the rule is
  unchanged.
- Everything downstream is as registered. The arm trains at the chosen iterations in phases 1 to 3 and in the study.
  Its failed rollouts count as H3a defects with defect share 1 (R7). The pilot prints its lr_failed outcome beside
  the failed h and K outcomes.

**Decision, part 3: backtracking Gauss-Newton for every projected arm ((a'); captain addendum A1, 2026-12-07; rule 3b of
2026-12-04).** The projection (`p3b/latent/integrate.py` `balance_project`, used by U+proj, U+F+proj, S, S-M, S-Pi, S-L
and the discrete-gradient step) first tries the full Gauss-Newton step and keeps it whenever it lowers the sample's
residual, that is its largest |cons - target| / (|target| + scale): the same norm, with the same scale, as the
registered Gauss-Newton tolerance, which declares a sample converged when that largest relative residual is at most
10⁻¹² (`balance_project`: `cur` and `lower` against `todo` and `info["converged"]`; captain condition B2 of
2026-12-12). Otherwise the step is halved, up to 8 times, until it
does; a trial with a non-finite constraint value never lowers the residual. A sample whose line search finds no lower
residual keeps its iterate and stops, unconverged, which counts as a projection defect (R7). Tolerance and iteration count
are unchanged (10⁻¹², 20). Wherever the undamped step lowered the residual, the iterates are identical to it
(`tests/test_r8_backtracking_gn.py`). Reason: this is the registered remedy for route R2, and R2 events occur on the
phase-1 learning-rate grid. It changes nothing where the undamped step works and applies to every projected arm alike. A
solver failure should not be scored as a model defect. Remaining failed rollouts still count as H3a defects (R7). The cost
is one extra evaluation of the constraints per Gauss-Newton iteration when the full step is kept. It is measured in the
timing jobs that run with the R8 kit and priced per key in `scripts/budget.py`.

**Decision, part 4: the rerun is a revision of its own (review of r8-t13, finding 3).** R8 changes what the phase-1
to phase-3 pieces compute, so phases 1 to 3 rerun as pilot revision `r8-h4` (`p3b/pilot/pieces.py` `PILOT_REVISION`,
`REDO_REVISION`). It runs at h = 4, the redo of PREREG 10, because under r5 S, S-L and S-Pi finished no learning-rate
run at h = 2. Every stage hash and kernel name of phases 1 to 4 differs from r5's and r5-h4's, so no earlier output
is reused or collected. Phase 0 (data, reference noise, decoder gate, C+L's K) does not depend on R8 and stays under
r5 (`BASE_REVISION`, author's decision 7). Under r8-h4, as under r5-h4, no further h redo is asked
(`tests/test_r8_revision.py`).

**Disclosure.** (a') and the learning-rate rule (part 2) were adopted before the freeze, on information-only diagnostics:
failure counts, sites and reasons, never a loss or an error value (results/r8_diag, 2026-12-01; results/r8_diag/confirm
kernels a and b, 2026-12-06/07; kernel c, S-Pi at h = 4 and lr 1e-3, 2026-12-07, read before the ruling that asked for the
rule first). Kernel d's counts (lr 3e-3) were downloaded and read on 2026-12-13, after the captain had approved the
rule on 2026-12-12 (decisions/20261212-ai-column-structure-R8-lr-text-a-prime-T13-pins.md, B1).

## 2. The compute ceiling: needed at the freeze

**What.** PREREG Section 11: a hard ceiling of 700 CPU-equivalent hours, with a reduction order that
removes only secondary items.

**Evidence** (Kaggle, `results/timing_arms.json`, `results/timing_concurrency_batch.json`,
`scripts/budget.py`, `docs/compute_3B.md`). The structured arms cost 19 to 26 × U per training iteration.
The study totals:

| h | training | total |
|---|---|---|
| 1 | 381 CPU-hours | about 650 |
| 2 | 756 CPU-hours | about 1,060 |

The totals assume 8,000 iterations and batched evaluation. The pilot sets h and the iteration count
blind to errors. S fails at h = 1 on the start-up interval in every test so far, so h = 2 is likely.
At h = 2 the whole reduction order saves about 204 hours, which leaves about 860. On Kaggle (free, 5
sessions, 4 runs each) 1,060 hours take about 4 to 5 days of compute.

**Update 2026-11-11: C+L.** These totals carry C+L at its budgeted 1 hour per run, which was never
timed. Measured on Kaggle after two rounds of speed-ups that keep its numerics (`results/timing_cplusl_train.json`):
8.1 s per iteration at the pilot's K = 4, that is about 18 hours per run and about 108 hours for the
six C+L cells. The totals rise by about 100 hours: about 750 at h = 1 and 1,160 at h = 2. The cells
resume across Kaggle sessions, so this is time, not feasibility.

**Options.**
- (a) Keep 700 and apply the reduction order. At h = 2 it is not enough, and further cuts would reach
  the primary design.
- (b) Raise the ceiling to the measured need with a margin (for example 1,200 CPU-hours), keeping the
  reduction order beyond it.
- (c) Redefine the ceiling in Kaggle session-hours, since the compute is free.

Any change is decided now, before the pilot sets h and before any error is seen, and it goes in the
rationale.

**Update 2026-11-16, revised 2026-11-17: re-derived need and the layout decided (T8 DOC-1, DOC-2,
DOC-3, DOC-5, DOC-7, R1-6, and an independent review of this pass).** The 1,300 hours (R2) rested on a hand
sum, in an undefined unit, without:
- C and MUSCL-C;
- the H6 searches;
- the gate wave;
- R1's slower autoencoders.

Now:
- **The unit** is Kaggle session hours, from each kernel's log (PREREG 11, `scripts/ceiling_ledger.py`).
- **The need** is computed by `scripts/budget.py` from the actual job list, on Kaggle timings taken after
  R3 (`results/timing_ceiling.json`; output in `results/budget_output.txt`, cited in
  `docs/compute_3B.md` §2).

**Decision (main session, on the author's standing instruction to choose the better option, 2026-11-17):
option (i).**
- **The ceiling stays 1,300 session hours.**
- **One-thread jobs run packed four per Kaggle session.** `kaggle/run_queue.py` `pack_jobs` packs them,
  and `kaggle/train_jobs.py` sets threads 1 and pack 4. The reason: one job given four threads runs no
  faster than on one (S at h = 2: 3.53 against 3.19 s per iteration, `results/timing_arms.json`), while
  four one-thread jobs give 1.99 × the throughput (`results/timing_concurrency_batch.json`).

Session hours at 8,000 iterations and K = 4, packed (each member 2.03 × slower with three others; a
kernel lasts as long as its slowest member):

| h | one-run CPU hours | session hours, packed | core after every reduction |
|---|---|---|---|
| 1 | 993.2 | 708.9 | 607.9 |
| 2 | 1,581.5 | 1,047.5 | 843.5 |
| 4 | 2,758.1 | 1,726.1 | 1,314.5 |

Reading the table:
- **h = 2** fits 1,300 with no reduction, and fits the freeze rule's 10 % margin (1,170).
- **h = 4** does not fit even after every reduction (core 1,314.5), so if the pilot chose h = 4 the
  design would be revised before the freeze (PREREG 11).
- **The rejected alternative, one job per session**, priced at the four-thread cost: 1,742.8 session
  hours at h = 2, with a core of 1,370.1. Its ceiling would have had to be about 1,920 (1,742.8 plus
  10 %).

h, the iterations, K and every error are still unknown, so all of this is blind: the pilot is redone for
R3, and it sets K again.

Assumptions, stated in `docs/compute_3B.md` §2:
- The packing slowdown was measured on d = 16 training only.
- The start-up of 300 s per session is a typical estimate.
- H6 takes 13 cycles to the cyclic steady state.
- The decoder-only floor is priced provisionally.
- FNO's evaluation is priced at S's step.

## 3. Already decided or set by rule (for reference)

- τ_ref, κ, τ_S, the violation thresholds and the defect bound are set by the pilot rules (PREREG
  Section 10). They are not choices.
- N_z stays 2048 (A) and 1024 (B): the data-cost contingency was not triggered (`docs/compute_3B.md`) on the
  Task 10 timing, which predates R3. The timing, grid convergence and data-cost decision are re-measured under R3
  (`kaggle/timing_jobs.py`, `scripts/merge_timing.py`, 2026-11-30), and the decision is re-read from that file; the
  reference gate refuses the pre-R3 file (`p3b.provenance.REFERENCE_PHYSICS`).
- The two water-vapour diffusivities are inherited from Paper 1 v2.0.1 unchanged and are not revisited: 2.5 × 10⁻⁵
  m² s⁻¹ in the axial dispersion (`p3b/materials.py`, D_L = 0.7 D_m + 0.5 d_p v/ε) and 2.6 × 10⁻⁵ m² s⁻¹ in the
  Glueckauf LDF coefficient (Paper 1's `D_M_WATER`). The reference data depend on them (PREREG Section 2).
- Venue route: a standard pre-registered article; primary target Machine Learning: Science and
  Technology (hub T4).
