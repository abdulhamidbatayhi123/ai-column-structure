# Pre-registration (Stage-1 draft): does thermodynamic structure help a learned reduced model of an open dissipative system through the constraint, the information, or the projection?

**Status.** Draft, approved by the author on 2026-11-05, not frozen. The author asked that the
design keep improving until the freeze. The Stage-1 version (2026-11-08) answers:
- a top-journal referee round (`research/review_round3_referee_2026-11-05.md`);
- an independent Claude Science review (hub `projects/ai-column-structure/REVIEW_cs.md`).

Revisions R1 to R6 (2026-11-12 to 2026-11-29, Section 12) followed the first pilot pass. Each change
is in `docs/prereg_rationale_3B.md`, which also holds every reason, so the rules
here stay operational. The freeze happens after the pilot (Section 10) and before any
confirmatory data: this file is copied to `PREREG_P3B.md` and deposited with the code and the pilot values, as
Section 12 states. Values marked ⟨pilot⟩ are set by the rules in Section 10. If the study goes to a
Registered Report, the pilot runs before the Stage-1 submission, so a Stage-1 reviewer sees
filled numbers.

Companion documents:
- the mathematics (`docs/formulation_3B.md`);
- the materials (`docs/materials_3B.md`);
- the literature (`docs/lit_review_3B.md`);
- compute (`docs/compute_3B.md`);
- terms (`docs/terminology_3B.md`).

## 0. At a glance

**The question.** Physics can enter a learned reduced model in three ways that are usually
confounded:
- as a *constraint* on the dynamics;
- as *information*: physically meaningful features the model can use;
- as a *projection* applied at rollout.

Separately, the model's energy and entropy can be *fixed from physics* or *learned*. This
study separates these effects in learned latent models of two open, advection-dominated,
dissipative systems:
- **A**, a non-isothermal adsorption column, with a MOF-303 isotherm and a second isotherm,
  Al-fumarate;
- **B**, a two-temperature packed-bed thermocline store with flow reversal.

It measures what each contributes to long multi-cycle stability, data efficiency,
short-horizon accuracy and design decisions. The structured model has exact balances and
non-negative total entropy production, with the energy and entropy fixed from
thermodynamics.

**Hypotheses** (Section 6; HL = Hodges-Lehmann estimate of the seed-averaged log error ratio S/U):

| | question | set, cycles | statistic | family | verdict words |
|---|---|---|---|---|---|
| H1 | Does structure keep long rollouts accurate? | A-primary long test, cycle 50 | ε_W,50 | Holm (H1, H2, H4) | SUPPORTED / SMALL / REFUTED (+REVERSED) / INCONCLUSIVE |
| H2 | Does structure learn from less data? | A-primary, models trained on 32 trajectories, cycles 1-6 | mean e_1..6 | Holm | as H1 |
| H4 | What does structure cost in short-horizon accuracy? | A-primary, full data, cycles 1-6 | mean e_1..6 | Holm | EQUIVALENT (±m) / S BETTER / S WORSE / INCONCLUSIVE |
| H3a | Is the structured model admissible as built? | validation and long validation | violation counts | verification | pass / defect |
| H3b | Does balance drift go with error in U? | A-primary long test, cycle 50 | Spearman ρ | secondary | as H1 (ρ) |
| H5 | Out of distribution (drier feed, hotter desorption) | A-primary OOD, cycle 20 | ε_W,20 | secondary | as H1 |
| H6 | Does structure give better designs? | 8 design scenarios, cycle-optimisation regret | regret | secondary | as H1 |
| R-H1, R-H2, R-H4 | the same, second isotherm (Al-fumarate) | as H1, H2, H4 | as H1, H2, H4 | replication, α 0.05 | as H1, H2, H4, then consistency words (Section 7) |
| B-H1, B-H2, B-H4 | the same, system B | as H1, H2, H4 | ε_Q (heat delivered) and e | generality, α 0.05 | as above |

**The design** (seeds per cell; "-" = not run):

| arm | what it is | A-primary full | A-primary size 32 | A-primary 16/64/128 | A-replication full / 32 | B full / 32 |
|---|---|---|---|---|---|---|
| U | unconstrained latent ODE | 5 | 5 | 3 | 3 / 3 | 5 / 5 |
| U+F | U with all of S's physical inputs (values and latent gradients) | 5 | 5 | - | 3 / 3 | 5 / 5 |
| U+F+proj | U+F's weights, S's projection at rollout (no training) | 5 | 5 | - | 3 / 3 | 5 / 5 |
| U+proj | U's weights, S's projection at rollout (no training) | 5 | 5 | - | - | - |
| U-long | U trained for S's wall-clock | 3 | - | - | - | - |
| P | U with physics penalties, weight fixed a priori | 5 | 5 | 3 | 3 / 3 | - |
| S | structured (fixed E and S, metriplectic term, port projection) | 5 | 5 | 3 | 3 / 3 | 5 / 5 |
| S-L | as S, with learned scalar potentials E_θ and S_θ | 5 | 5 | - | - | 3 / 3 |
| S−M | S without the metriplectic term | 5 | - | - | - | - |
| S−Π | S without the in-field port projection (the balance equalities and the entropy correction of formulation 5.3); the integrator's post-step balance projection (formulation 5.4) is kept, as for every projected arm | 5 | - | - | - | - |
| FNO | autoregressive 1-D Fourier neural operator (descriptive) | 3 | 3 | - | - | - |
| C | consistent finite-volume scheme, 16/32/64/128 cells, compensated (no learning) | 1 (deterministic) | - | - | 1 | 1 |
| C+L | C at 32 cells with learned non-negative closure multipliers | 3 | 3 | - | - | - |
| MUSCL-C | second-order C, not proven consistent (descriptive) | 1 | - | - | - | - |

**Expected outcomes, and why each is publishable.**
- **If S beats U+F, U+F+proj and S-L:** structure helps through the constraint itself, and
  fixing the potentials from physics beats learning them. That is a positive, mechanistic
  result.
- **If S beats U, U+F beats U and S is equivalent to U+F:** the gain is information, not
  constraint. That is a useful negative result for the structure-preserving literature.
- **If nothing beats U and S's projections are free of defects:** structure buys
  admissibility only. That is the program's standing warning, now tested with the strongest
  controls.
- **If arm C or C+L is shown non-inferior to S at no lower throughput:** learned latent models
  are unnecessary for these systems, a direct message to the field.
- **If the systems disagree:** the result does not generalise, and the paper says so.

## 1. Background and the prior

Paper 1 of this program (archive v2.0.1, doi:10.5281/zenodo.23704400, the release whose solver files this study
imports unchanged and checks by SHA-256, `p3b/_paper1.py`; numbers from its `results/l4b_v3_verdict.json` via
`paper/numbers.tex`, identical in its earlier record v1.0.5, doi:10.5281/zenodo.23323685) measured what a
physics-residual loss does for a neural surrogate of the same column. On held-out materials,
the best physics-weighted arm (weight 10⁻⁵) had error 0.0211 against 0.0231 for its data-only
twin, a 9 % gain. On held-out times it gave nothing (0.0132 against 0.0131). Arms that abandoned
the data fit were excluded as failed to train: two on held-out materials (fixed weight 1 and self-adaptive
weighting) and three on held-out times (also gradient-norm balancing at target ratio 10). Physics as a loss therefore helps only when it is weighted
small. This study asks the stronger question: what physics buys when it is built into the
model rather than added to the loss, and which part of it does the buying.

## 2. Systems, materials and data

**System A, the adsorption column.** The reference is the consistent column of formulation
Sections 3 and 4:
- dilute-solute gas model (the author's decision, 2026-11-05);
- water heat capacity c_w = 33.6 J mol⁻¹ K⁻¹;
- convection by the hybrid scheme (Spalding 1972; Patankar 1980): first-order upwind plus the
  physical dispersion and conduction lowered, per face, by the upwind truncation term and
  clipped at zero (the same rule as arm C). At N_z = 2048 the clip never bites
  (`verify/clip_shares.json`, recomputed under R3: numerical dispersion at most 1.5 % of the
  physical one and numerical conduction at most 0.6 %), so the
  reference is central differencing with the physical coefficients, and it keeps the
  consistency proof because it is written as upwind plus non-negative diffusion;
- exact discrete-gradient Fick dispersion;
- wall and convection as ports;
- N_z = 2048.

Bed: ε 0.39, ρ_p 1050 kg m⁻³, d_p 3.25 mm, L 0.10 m, D_in 0.05 m, h_w 10 W m⁻² K⁻¹. Axial
effective conductivity (revision R3, `p3b/packed_bed.py`):
`k_z = 0.10 + 0.5 ρ_g C_pg v d_p + Φ (ρ_g C_pg v)² / (h_eff a_s)` W m⁻¹ K⁻¹.
- 0.10 is Paper 1's constant, the stagnant part.
- The second term is the fluid's axial dispersion, 0.5 Pr Re k_g (Wakao and Kaguei 1982).
- The third term is the fluid-solid resistance that a one-temperature model must carry, by the
  equivalence of Vortmeyer and Schaefer (1974) for moving fronts:
  - a_s = 6(1−ε)/d_p;
  - Φ = (κ/(1+κ))² with κ = (1−ε)ρ_p C_ps/(ε ρ_g C_pg), so Φ > 0.998;
  - h from Wakao, Kaguei and Funazkri (1979), Nu = 2 + 1.1 Pr^(1/3) Re^0.6, with superficial v;
  - the pellets' internal resistance by Jeffreson (1972), 1/h_eff = 1/h + d_p/(10 k_p), with
    k_p = 0.12 W m⁻¹ K⁻¹. That is the one measured aluminium-fumarate value (Gkaniatsou et al.
    2021); none exists for MOF-303, and shaped MOFs span 0.07 to 0.16.
- Air's μ and k are taken at 293.15 K, the state Paper 1's ρ_g and C_pg describe (Lemmon and Jacobsen
  2004; `verify/r3/properties.py`).

The resulting δ_eff = (k_z − 0.10)/(ρ_g C_pg v d_p) runs from 0.77 at v = 0.03 m s⁻¹ to 1.65 at
0.30 m s⁻¹. Its low end is Yagi, Kunii and Wakao's (1960) measured one-phase δ of 0.7 to 0.8.
The LDF coefficient follows from the pellet by Paper 1's Glueckauf relation with the
material's own isotherm. The molecular diffusivity of water vapour in air enters with two values, both inherited
from Paper 1 (release v2.0.1) unchanged: 2.5 × 10⁻⁵ m² s⁻¹ in the axial dispersion D_L = 0.7 D_m + 0.5 d_p v/ε
(Ruthven's form, as in Paper 1's `build_physics`) and 2.6 × 10⁻⁵ m² s⁻¹ in the Glueckauf LDF coefficient (Paper
1's `D_M_WATER`).

**Materials** (fixed now, before the pilot; `docs/materials_3B.md`, numbers from
`verify/materials/fit_isotherms.json`):
- three-term isotherms fitted to the published 30 °C isotherms (Hanikel et al. 2019, Fig. 2);
- **MOF-303** (primary): step at RH 0.129, n 9.2;
- **Al-fumarate** (replication): step at RH 0.256, n 18.6;
- concentration-based heats from the measured temperature shift of the step: −ΔH = 51.3
  (MOF-303) and 48.5 kJ mol⁻¹ (Al-fumarate).

These are fits to figure readings, labelled so wherever they are used. Paper 3A decision, as
of 2026-11-08: no frozen 3A potential exists, so these fits are primary. A 3A potential
enters later as a secondary arm, by the rule in `docs/INTERFACE_3A.md`.

**Cycle (A).** A co-current two-step temperature swing:
- adsorption at (RH_ads, T_ads), wall at T_ads, for α t_st;
- desorption with the same absolute humidity heated to T_des, wall at T_des, for β α t_st.

The bed starts at equilibrium with a trace humidity of 10⁻⁴ c_in.

**System B, the thermocline store** (formulation Section 7). Water through a packed bed of
rock, with fluid and solid temperatures, local exchange, conduction in both phases and wall
loss to an ambient bath at 293.15 K. Charging: hot water at T_hot enters at z = 0, for α t_front. Discharging: cold water at
T_cold enters at z = L, for β α t_front. The bed starts uniform at T_cold. Bed and fluid
properties are those of `verify/thermal_store.py` (ε 0.38, quartzite-like solid, L 1.0 m), with
N_z = 1024 ⟨grid-convergence check in the pilot⟩. The fluid's axial conductivity includes the
flow-dependent dispersion, `k_f = 1.5 + 0.5 ρ_f c_f |v| d_p` with rock d_p = 5 cm.

The fluid-rock exchange follows the flow (revision R3), `h_v(|v|) = a_s h_eff`:
- a_s = 6(1−ε)/d_p;
- h from Wakao, Kaguei and Funazkri (1979), the same correlation as in system A;
- 1/h_eff = 1/h + d_p/(10 k_rock) (Jeffreson 1972), with k_rock = 4.99 W m⁻¹ K⁻¹ for quartzite
  (Robertson 1988, USGS OFR 88-441, Table 13);
- water's μ and k are taken at 318.15 K, the state the store's ρ_f and c_f describe (IAPWS 2008 and
  2011).

This gives h_v from 1.40 × 10⁴ to 2.87 × 10⁴ W m⁻³ K⁻¹ over v = 0.5 to 3 mm s⁻¹, where the
constant was 2 × 10⁴. The Biot number hd_p/(2k_rock) reaches about 3.2 at the highest flow, near
the limit of about 4 quoted for Jeffreson's correction, so the correction is approximate there.

The reference uses the same hybrid scheme as system A
(numerical conduction at most 1.9 % of the physical one at 1024 cells, `verify/clip_shares.json`).

**Sampling** (scrambled Sobol, seeds fixed in `scripts/design_sets.py` before the pilot):

| system | quantity | train and in-distribution | OOD (A-primary only) |
|---|---|---|---|
| A | RH_ads | 0.20 to 0.60 | 0.10 to 0.20 (partial step) |
| A | T_ads | 293 to 308 K | same |
| A | T_des | 333 to 363 K | 363 to 383 K |
| A | v | 0.03 to 0.30 m s⁻¹ | same |
| A | α, β | 0.5 to 1.2; 0.5 to 1.0 | same |
| B | T_hot, T_cold | 343 to 363 K; 293 to 303 K | - |
| B | v (superficial) | 0.5 to 3.0 mm s⁻¹ | - |
| B | α, β | 0.4 to 0.9; 0.6 to 1.0 | - |

For the replication isotherm the RH_ads box straddles the step. R-H1 and R-H2 are
therefore also reported stratified by RH_ads below and above 1.2 × the step RH at T_ads.

**Stored per snapshot** (formulation Section 5.2), float32, 200 snapshots per cycle, 100 in each
half-cycle (the half-cycles differ in length, so the snapshot interval differs between them):
- block averages of the conserved variables over 16 fine cells (A: (n, a, u); B: (u_f, u_s));
- the fine outlet state;
- the exact wall heat per block;
- cumulative port fluxes.

**Sets** (generated once, never regenerated; trajectories × cycles):

| set | A-primary | A-replication | B | use |
|---|---|---|---|---|
| pilot | 48 (32 × 6 train, 16 × 60 validate) | 8 × 60 (6 training, 2 validation) | 8 × 60 (6 training, 2 validation) | Section 10 only; never confirmatory |
| train pool | 256 × 6 | 256 × 6 | 256 × 6 | fitting; nested subsets 16 ⊂ 32 ⊂ 64 ⊂ 128 ⊂ 256 |
| validation | 32 × 6 | 32 × 6 | 32 × 6 | the decoder gate, H3a |
| long validation | 4 × 60 | 4 × 60 | 4 × 60 | the decoder gate at cyclic steady state, H3a |
| long test | 48 × 60 | 48 × 60 | 48 × 60 | H1, H2 (its cycles 1-6), H3b, H4 |
| OOD test | 24 × 30 | - | - | H5 |
| design scenarios | 8 operating scenarios | - | - | H6 |

**Data-cost contingency**, applied identically to every system and material if the pilot's
reference timing (CPU time on an idle Kaggle CPU session, never the laptop) exceeds the budget
by more than 2×, in this order, each step only while the budget is still exceeded:
1. N_z halved, and halved again, as long as Paper 1's grid-convergence criterion passes at
   the new N_z against 2 N_z (the coarsening factor onto 128 cells stays an integer, so
   N_z ≥ 256). Weakens nothing: the reference stays grid-converged by the same criterion.
2. Long tests cut to 40 cycles, with H1 at cycle 30 and the long-validation check at cycles
   20 to 40. Weakens H1 (a shorter horizon) and H3b; H2 and H4 are unaffected.
3. Train pools cut to 192 ("full data" then means 192). Weakens H2 (a narrower size range).
4. The replication material's long test cut to 24 trajectories. Weakens the replication
   words of Section 7 for that material only (they are printed with their power).

If the budget is still exceeded after step 4, the study is reported as infeasible at this
compute, with the measured costs, and no confirmatory test is run.

## 3. Arms: definitions

All learned arms share, per seed, system and training size, one frozen autoencoder (Section
4). They differ only in their dynamics. Every arm is trained on multi-step rollouts under the
hyperparameters of Section 4.

- **U.** `dz/dt = f_θ(z, u(t))`.
- **U+F.** f_θ also receives Ê, N̂, Ŝ, P_E, P_N, Φ_S and the latent gradients ∇Ê, ∇N̂, ∇Ŝ
  (system B: no N terms), with no constraint.
- **U+proj and U+F+proj.** The trained U and U+F, rolled out with S's projection
  (formulation, Section 5.4) after every step. No retraining.
- **U-long.** U trained for the iterations that fit S's measured wall-clock.
- **P.** U plus soft penalties on the water-balance and energy-balance residuals and on
  negative total entropy production of the decoded state. The penalty weight is fixed a
  priori: the penalty equals 1 % of the data loss at initialisation (Paper 1 found that only
  small weights help).
- **S.** Formulation, Section 5.3: `dz/dt = P A Aᵀ P ∇Ŝ + Π[G_θ]`, with Ê, N̂ and Ŝ the
  physical functionals of the decoded fields. The port fluxes come from the decoded outlet
  channels and the known feed. RK4 with Gauss-Newton balance projection.
- **S-L.** As S, but the metriplectic term uses learned scalar potentials E_θ(z) and S_θ(z),
  with degeneracy with respect to ∇E_θ and ∇N̂. The port term is S's own Π[G_θ], unchanged:
  the physical Ê, N̂ and Ŝ and their port fluxes exist whatever potentials the bracket uses,
  so S and S-L differ in the bracket's potentials alone and the contrast isolates "fixed
  physical potentials" (revised after the cs-org1 review T5, F3). This is the
  tLaSDI/GFINN-style control for that attribution.
- **S−M and S−Π.** S without the metriplectic term, and S without the in-field port projection (the balance equalities and the entropy correction of formulation 5.3); the integrator's post-step balance projection (formulation 5.4) is kept, as for every projected arm.
- **FNO.** An autoregressive 1-D FNO on the stored coarse fields and outlet channels,
  conditioned on the cycle inputs: 4 Fourier layers, 16 modes, width 64. Same multi-step
  rollout training and budget rule.
- **C.** The consistent finite-volume scheme on 16, 32, 64 and 128 cells, with the hybrid
  scheme of the reference (Spalding 1972; Patankar 1980; the truncation term as in Lantz
  1971):
  - `D_L,eff = max(0, D_L − u Δz/2)`;
  - per face, `k_z,eff = max(0, k_z − (ρ_g C_pg + c̄ c_w) v Δz/2)`, with c̄ the face mean;
  - system B: `k_f,eff = max(0, k_f − ρ_f c_f |v| Δz/2)`.

  With the flow-dependent coefficients, the clip bites only at 16 cells
  (`verify/clip_shares.json`, recomputed under R3): in system A's mass equation over the whole
  velocity box, and in system B's thermal one. Under R3, system A's k_z exceeds the upwind conduction
  even at 16 cells, so its thermal clip no longer bites. That grid stays over-diffusive by construction, which the paper
  states. From 32 cells up the compensation is complete over the whole velocity box.
  Integration tolerances (rtol 10⁻⁶, atol 10⁻¹⁰) are the same for C's accuracy and its timing,
  because the compensation assumes the semi-discrete scheme. C's fields are mapped to the 128
  cells by a conservative piecewise-linear reconstruction of the conserved variables (minmod
  limiter, mean-preserving in every C cell, so N and E are unchanged). A staircase injection
  would add a pure representation error to e_50 that has nothing to do with C's dynamics
  (cs-org1 review T5, F2 (i)). Two sensitivity scores are reported beside it: piecewise-constant
  injection, and e on C's own grid against the reference block-averaged to it. ε_W and the
  outlet channels are C's own and do not depend on the mapping. It runs on all systems and
  materials.
- **C+L.** C at 32 cells, with learned non-negative multipliers on D_L,eff, k_z,eff and the
  LDF coefficient (defined for system B, on k_f,eff and the exchange coefficient h_v, but run on A-primary
  only, as the design table says). Each multiplier is
  the softplus of an MLP (3 local inputs → 32 → 32 → 1) of the cell state, initialised at
  exactly 1 so that C+L starts as C. It is trained on the same coarse data and iteration
  budget, with gradients through implicit-Euler steps (K substeps per snapshot interval, K
  set in the pilot, Section 10), and it is evaluated with the same steps, so training and
  evaluation use one integrator. Implicit Euler adds its own numerical diffusion (Lantz 1971), which
  the multipliers can only partly offset because they are non-negative; the paper states this
  limit. Every Onsager block stays positive semi-definite, so C+L is consistent by
  construction (formulation, Section 4.2). A hybrid that learns a correction to the convective
  flux would be stronger where the scheme is over-diffusive, but it leaves the consistency
  proof; it is named as future work.
- **MUSCL-C.** C with a van Leer reconstruction, 32 and 64 cells. Descriptive, and labelled
  "not proven consistent". The Bregman proof covers first-order upwind plus non-negative
  diffusion, which includes the hybrid scheme of C and the reference, but not limited
  reconstructions.

## 4. Hyperparameters (fixed now; the pilot sets only what Section 10 lists)

| item | value |
|---|---|
| autoencoder | MLP; encoder 386 → 256 → 256 → d, decoder d → 256 → 256 → 386 (128 cells × 3 channels + 2 outlet channels; system B: 128 × 2 + 2, its outlet channels being T_f at both ends, pre-freeze revision R4), SiLU; standardised channels; MSE loss plus 1 × the mean squared balance errors of 5.1 (normalised as there; pre-freeze revision R1, Section 12); Adam, learning rate 10⁻³ with cosine decay to 10⁻⁵, batch 256 snapshots, 60 epochs |
| latent dimension d | the smallest in {16, 24, 32, 48, 64} that passes the decoder gate (Section 5.1) at full data, then fixed for every size and arm of that system and material. If none passes, a fixed 1-D convolutional decoder (4 layers, 32 channels) is tried on the same grid before "not testable" is declared |
| dynamics networks | U: f_θ is an MLP (d + inputs) → 128 → 128 → 128 → d, SiLU. S: G_θ the same; A(z) an MLP d → 128 → d·d (rank d). S-L: E_θ and S_θ are MLPs d → 64 → 64 → 1. Widths of U, U+F, P and FNO are adjusted so that the trainable dynamics parameters match S's within ±5 % (counts printed in every results file) |
| cycle inputs | log c_in, T_in, T_w, v, and the flow direction (system B), standardised |
| training | Adam; learning rate from {3×10⁻⁴, 10⁻³, 3×10⁻³}, chosen per arm in the pilot (Section 10); cosine decay to 10⁻⁵; batch 8 windows × 20 snapshot intervals × h RK4 steps (640 h dynamics evaluations per iteration); one fixed iteration count for every arm (pilot rule); **the final checkpoint is used, with no early stopping** |
| loss | MSE of the decoded standardised channels along each window, the outlet channels included, equal weights |
| time scale and initialisation | every learned vector field works in units of a reference time, the median snapshot interval of the training set (U and U+F: network output divided by it; S and S-L: G divided by it and A by its square root; S's A also by the square root of √(10³κ), the pilot median |P∇Ŝ| that κ comes from, so that its metriplectic term has the scale of the reference time whatever the units of entropy, a positive constant that leaves the bracket's symmetry, semidefiniteness and degeneracy unchanged; S-L's potentials are learned and of order one), while integration and the balances stay in seconds; it is saved with every model. Every state-update network starts at a zero increment (last layer zero: U, U+F, the G of S and S-L, the FNO heads), and S's A(z) starts small (last layer × 10⁻²), because A Aᵀ has zero gradient at A = 0. The same rules for every arm |
| diverged windows | a training window whose rollout is non-finite, or whose gradient is non-finite, is not applied; both counts are reported per run. A run with more than 5 % of iterations skipped is reported as a deviation for that arm, with its count, and is not re-run with other settings |
| integrator | RK4 with step h (pilot rule) |
| projection | pseudo-inverse rank tolerance 10⁻⁸ (relative singular value of B = [∇Ê, ∇N̂] with its columns scaled to unit norm, and of the balance Jacobian with its rows scaled to unit norm: ∇Ê and ∇N̂ differ by about \|ΔH\| in units, and the tolerance must measure their angle, not their units; the projector and the minimum-norm steps are unchanged by the scaling); κ = 10⁻³ × the pilot median of \|P∇Ŝ\|²; "κ binds" when \|P∇Ŝ\|² < 10 κ |
| P | penalty weight fixed a priori (Section 3) |

## 5. Metrics and gates

**Metrics.**
- **Field error e_k:** Paper 1's normalised RMSE (the RMSE of a field over the cycle's
  snapshots and the 128 coarse cells, divided by that field's range in the reference cycle),
  computed on the physical fields (system A: c, q, T; system B: T_f, T_s) and averaged over
  them, for cycle k. Each field's value is reported. The stored channels are logarithms in
  system A, and 0.02 of the log c range (about 9, from the 10⁻⁴ c_in trace) would allow about
  18 % pointwise error in c, so the physical fields carry the metric (plan 2 review).
- **Working capacity (A):** `W_k = ∫_des v (c_out − c_in,des) dt`, the net release, from each
  arm's own outlet. Its error is ε_W,k.
- **Heat delivered (B):** `Q_k = ∫_dis v ρ_f c_f (T_out − T_cold) dt`. Its error is ε_Q,k.
- **Cyclic steady state (reference):** the first cycle k ≥ 2 with
  `|W_k − W_(k−1)| / |W_k| < 10⁻³` (system B: Q_k), with W_k and Q_k integrated over the whole
  half-cycle from the stored reference ports.
- **Failure at cycle k:** a non-finite state, ε > 0.5 or e_k > 0.5. Values are capped at 0.5
  from then on.
- **Violations** (every arm, per step):
  - water and energy balance residuals, `|N̂_{k+1} − N̂_k − Q_RK4[P_N]|`, using each arm's
    own RK4 stages;
  - normalisation: by the cycle's feed water, and by `|ΔH| W_ref + ∫|wall heat_ref| dt`
    (system B: `Q_ref + ∫|wall loss| dt`);
  - threshold: 10 × the reference's own floor, the 99.9th percentile of the same residual on
    stored pilot data with ports computed as the models compute them;
  - entropy: total production below −τ_S;
  - projection defects: rank or κ binding;
  - system B's outlet temperature in every port and metric is the outflow end of the two end channels
    (T_f at z = 0 and z = L) by the flow direction of the interval (or, for a snapshot metric, of the
    snapshot); both channels are continuous through the flow reversals (pre-freeze revision R4, Section 12).
- **Cost:** single-trajectory latency (CPU-seconds per simulated cycle, batch 1) and batched
  throughput (trajectory-cycles per CPU-second at batch 48), both measured as CPU time on an
  idle Kaggle CPU session with 4 threads, the same session type for every arm, never on the
  laptop. The learned arms batch 48 trajectories in one tensor; C, C+L and MUSCL-C, whose
  stiff solvers run one trajectory per process, run 48 trajectories as parallel processes on
  the same 4 cores, so every arm is charged the CPU time it actually uses (cs-org1 review T5,
  F2 (ii)).
- **Mechanism diagnostics** (exploratory, every arm):
  - (i) the split of `W^pred − W^ref` into inventory error and outlet-shape error, per cycle;
  - (ii) the norm of the latent displacement in the null space of B = [∇Ê, ∇N̂], cycles 1 to
    60;
  - (iii) the per-cycle growth rate of e_k after the cyclic steady state.

**Gates** (checked before any comparison, blind to arms):
- **5.1 Decoder gate.** All seeds of the full-data autoencoders must meet, on validation:
  - field nRMSE ≤ 0.02 for each physical field separately (the e_k metric per field, averaged
    over the validation trajectory-cycles; Paper 1 forbids pooling fields of very different
    variance), with the stored-channel version reported beside it;
  - outlet RMSE of c_out/c_in ≤ 0.02, and of (T_out − T_low)/(T_high − T_low) ≤ 0.02;
  - |N̂ − N| ≤ 0.01 W_ref and |Ê − E| ≤ 0.01 (|ΔH| W_ref + ∫|wall heat| dt) (B: the analogues), each
    balance error taken as its maximum over every validation snapshot (not an average).

  The same must hold on long validation at cycles 40 to 60, if the pilot shows the cyclic
  steady state after cycle 6. Decoder error is also reported on the OOD set and at cycle 50.
- **5.2 Competence gate.** U and S must each reach in-distribution e (cycles 1 to 6) ≤ 0.10
  at full data. The pre-declared outcomes:
  - both fail: "two incompetent models";
  - only U fails: "only the structured model is competent";
  - only S fails: "structure prevents a competent fit".
- **5.3 Reference gate** (formulation, Section 6). It requires:
  - the Paper 1 limit at N_z = 2048;
  - closure: float64 rate identities ≤ 10⁻¹²; integrated closure with cumulative-flux states
    ≤ 10 × rtol; stored data ≤ 10⁻⁵;
  - non-negative fine production on cells above the entropy floor, with the share below it
    reported;
  - grid convergence;
  - the cyclic-steady-state cycle per trajectory;
  - `min_t (dS̄/dt − Φ_S) ≥ −τ_ref` on every stored trajectory, per snapshot interval, with Φ_S
    from exact cumulative entropy ports (stored as ODE states, so no output quadrature enters).
    τ_ref is the reference's own noise floor for this statistic: the same statistic computed
    with the fine entropy (whose production is non-negative by proof) is negative only through
    numerical error, and τ_ref is 10 × the 99.9th percentile of that negative part over the
    pilot, but at least 10 × rtol × the median entropy turnover rate.

  Coarse violations are reported, and S is declared over-constrained there.

## 6. Tests and verdict words

**Unit and estimator.** The unit is a test trajectory. Its value is the seed-averaged log
error ratio, arm over U. The estimate is the Hodges-Lehmann (HL) estimator of these values,
which is the parameter the signed-rank test targets. "Ratio" means exp(HL).
- **(a)** One-sided Wilcoxon signed-rank test at the hypothesis's level α_h (Holm-adjusted
  in the primary family). Zeros by Pratt's method, and their number reported.
- **(b)** The (1 − 2α_h) two-sided percentile bootstrap interval of HL lies on the declared
  side of 0. Seeds are crossed with trajectories (the same trained models are evaluated on
  every trajectory), so each of the 10,000 draws resamples trajectories and seeds
  independently, once each, and recomputes the seed-averaged values from the drawn seeds: the
  pigeonhole bootstrap for crossed designs (Owen, Ann. Appl. Stat. 1, 386-411, 2007). It
  carries the seed component that (a) conditions on, so (b) is the more conservative of the
  two (cs-org1 review T5, F5).
- **α_h** is the Holm level at which the hypothesis is tested in step-down order,
  α/(k − r + 1) for the hypothesis with the r-th smallest p-value among k. For a hypothesis
  step-down did not reach, α_h is the level it would have had if step-down had continued; its
  REFUTED interval uses that level.

Both conditions run at the same level. A trajectory × seed variance decomposition is
reported. Inference is over trajectories for these training runs, with seed variance shown
beside it.

**Directional words** (H1, H2, H5, H6, H3b on ρ; the first that applies):
1. **SUPPORTED:** (a) and (b) hold, and the ratio ≤ 0.8.
2. **SMALL:** (a) and (b) hold, and the ratio is in (0.8, 1).
3. **REFUTED:** the (1 − 2α_h) interval of the ratio lies entirely above 0.8. The qualifier
   **REVERSED** is added when the interval lies entirely above 1, meaning S is
   significantly worse.
4. **INCONCLUSIVE:** otherwise, printed with the decision rule's power.

**H4 words.** The test is TOST (two paired one-sided t-tests on the trajectory-level log
ratios) with margin ±log m, m = 1.10. If the pilot's upper-80 % SD gives power < 0.8 at the
Holm worst case, m is widened to the smallest value reaching 0.8, capped at 1.20. Beyond
that, H4 is demoted to secondary.
- **EQUIVALENT (±m):** both one-sided tests reject at H4's Holm level α_h (the TOST is in
  the primary family).
- **S WORSE:** the lower bound of the 90 % interval (α = 0.05) exceeds log m.
- **S BETTER:** the upper bound of the 90 % interval lies below −log m.
- **INCONCLUSIVE:** otherwise.

S WORSE and S BETTER are directional descriptions outside the Holm family, at α = 0.05.

**H3a** is checked on validation and long validation before any test set is opened. It passes for a
key when, on the full-data cells and pooled per arm and set over all trajectories and seeds, every projected arm
stays within the projection-defect bound of the pilot and within 10⁻⁴ of its snapshot intervals for balance
violations, and the arms that carry the entropy correction (S, S−M, S-L) also within 10⁻⁴ for entropy violations
(R7). A defect allows only these fixes, in order, each applied at rollout, without retraining, to every projected
arm (S, S−M, S−Π, S-L, U+proj, U+F+proj):
1. halve h;
2. the discrete-gradient integrator.
(The Stage-1 ladder had κ × 10 as a third fix; R7 removed it because it raises the κ-binding flag rate and the
residual deficit by construction.)

Defects that first appear on a test set are reported as deviations and never fixed.

**H3b** uses seed-averaged values per trajectory (n = 48) and a permutation p-value. It is
described as an association.

**H5:** 24 trajectories, α 0.05. It is "not interpretable as a dynamics result" if the OOD
decoder error exceeds the Section 5.1 thresholds.

**H6** (design decisions), 8 operating scenarios:
- Each scenario fixes (RH_ads, T_ads, v) and maximises the cyclic-steady-state productivity
  W_CSS/(t_A + t_D) over (α, β, T_des) on a 6 (α) × 6 (β) × 5 (T_des) grid inside the training box.
- Each arm's optimum is re-simulated with the reference. The reference also evaluates a
  20-point Sobol design per scenario.
- The benchmark set is fixed: the 20 Sobol points plus the reference-evaluated optima of the
  five H6 arms below. These five are never removed by the reduction order of Section 11, so
  no arm added or dropped elsewhere changes any regret (cs-org1 review T5, F7).
- Regret is `1 − (reference productivity at the arm's optimum)/(best reference productivity
  in the benchmark set)`. An arm that hits the best design has regret 0, so the words use
  the floored ratio (r_S + 0.01)/(r_U + 0.01): regret differences below 1 % of the best
  productivity are treated as immaterial.
- The unit is a scenario (seed-averaged), α 0.05, words as H1, applied to that ratio. Ties
  (both arms at the same design) give a zero, handled by Pratt's method and counted.
- Arms: U, U+F, S, C (32 cells) and C+L.
- With 8 scenarios the smallest attainable one-sided p is 1/256, and fewer with ties. H6 is
  expected to be INCONCLUSIVE, and its result is printed with that expectation beside it.

**Attribution** (applies whenever S is credited: rows 2 to 7, 9 and 12 of Section 8). "S
beats X" means (a) and (b) hold for S against X, at α 0.05.
- If S beats U+F: **"the constraint"**.
- If S beats U+F+proj: **"the constraint in training"** (U+proj is reported beside it).
- If S beats S-L: **"fixed physical potentials"**.
- If S does not beat U+F, U+F beats U, and S against U+F is EQUIVALENT by the H4 TOST with
  the H4 margin: **"the physical information, not the constraint"**.
- If S does not beat U+F and U+F beats U, but S against U+F is not EQUIVALENT: **"the
  information suffices; the constraint's added value is unresolved"**. A non-significant
  test is never read as equality (cs-org1 review T5, F4).
- If S does not beat U+F and U+F does not beat U: **"not separable from the information at
  this power"**.

**Arm C, C+L and cost.** A three-way statement fixed in advance, on ε_W,50 and e_50 with
margin 1.10, each test one-sided at α 0.05, Holm over the C grids and C+L. The burden of
proof lies on the claim that is printed, never on its competitor (cs-org1 review T5, F2):
- **"useful against the coarse solver"** only if S is shown **superior** to every C grid and
  to C+L in both metrics, at no lower batched throughput;
- **"a coarse consistent solver makes the learned model unnecessary for this system"** only
  if some C grid or C+L is shown **non-inferior** to S in both metrics at no lower
  throughput;
- otherwise **"unresolved against the coarse solver"**.

**Secondary contrasts** (intervals, no words):
- P against U and S;
- S−M and S−Π against S;
- U-long against U;
- U+proj against U (projection at rollout without training; R7);
- FNO against S and U;
- MUSCL-C against C;
- every arm on the accuracy-cost plane.

**Descriptive sensitivity analyses:**
- degraded data, 1 % multiplicative noise on the stored fields at size 32 (U, U+F, S);
- the next passing latent dimension (U, U+F, S; 3 seeds; H1 and H4 statistics);
- the decoder-only floor (R1; `p3b/eval/floor.py`), reported beside H1 and H5 and never removed by the reduction order. For
  each test trajectory and cycle, ε_W and e are computed with no learned dynamics:
  - for U-type arms, on the encoded and decoded reference states;
  - for projected arms, per snapshot interval and independently (no state carried between intervals):
    one projected step from the encoded reference state enc(x_i), with the constant latent field
    (enc(x_{i+1}) − enc(x_i))/Δt_i and the projection of the projected arms, decoded and scored at
    snapshot i+1. Only the intervals between stored snapshots are stepped.
- the autoencoder-loss sensitivity (R1): U and S (3 seeds; H1 and H5 statistics) with a plain-MSE
  autoencoder of the same d, always run (R7); where that autoencoder fails the gate of 5.1, its results are
  printed with the failure beside them;
- the sensitivity of the entropy-violation counts to τ_S (R4; T10 review M3), on every key: per arm and test
  trajectory, the minimum entropy residual rate (production per second); the violation counts at τ_S as
  registered and at the alternative "negative part" reading (10 × the 99.9th percentile of max(0, −x) over all
  intervals, floored the same way); and the pilot τ_S with a bootstrap interval over the pilot trajectories
  (2,000 resamples of trajectories). For Al-fumarate the two readings give 2.70 and 0.72 against a median
  production of 0.127; MOF-303 and B are at the floor under both;
- the 3A potential, when available.

**Analysis specification (pre-freeze revision R6).** The whole analysis is the committed code
`p3b/stats/analysis.py` (`scripts/analyse.py <results dir> <out.json>`), which reads nothing but the result files and
prints every word below. Where Sections 5 to 8 left a choice open, it is fixed here:
1. **Holm.** Condition (a) "at α_h" means rejection by Holm step-down. The primary family is H1, H2 and H4; H4's
   p-value is its TOST p (the larger of the two one-sided p). If H4 is demoted, the family is H1 and H2 (k = 2;
   the power computation of Section 9 used α/3, which is conservative for k = 2). Every rejection is p ≤ level.
   A hypothesis that cannot be tested (Item 9) enters the family with p = 1 and k unchanged.
2. **Pairing seeds.** A log ratio is formed per seed index: the arms of one seed share that seed's autoencoder.
   Two learned arms with different seed counts are compared on their common seeds. A deterministic solver arm
   (C, MUSCL-C) is the same for every seed and is paired with each seed of the other arm.
3. **Bootstrap.** Every interval uses 10,000 pigeonhole draws with random seed 0 (numpy default_rng).
4. **Competence gate (5.2).** On the validation set (the in-distribution set read before any test set opens), at
   full data: the mean over trajectories and seeds of mean e_1..6, for U and for S, per system and material.
5. **Gate failures (row 1).** The reference gate prints "the reference gate failed: <criterion>"; the decoder gate
   prints its words of Section 4 ("not testable"); the competence gate its three outcomes of 5.2. No comparison is
   computed for a system whose gate failed, and its words count as NOT INFORMATIVE in Section 7.
6. **H3a and the test sets.** H3a's record is "pass", or "defect" once every fix of the ladder has been applied
   and a defect remains (the record lists the fixes applied). The test sets open after either final record, never
   while a fix is pending, so that rows 8b and 10b can be evaluated. Defects first seen on a test set are counted
   and reported and do not change H3a.
7. **H3b.** Balance drift is U's water-balance residual summed over the steps of cycle 50 and normalised by that
   cycle's feed water (Section 5, Violations), seed-averaged per trajectory; its association with ε_W,50 is
   Spearman's ρ with a one-sided permutation p (ρ > 0; 10,000 permutations, seed 0) and a 90 % bootstrap interval
   over trajectories. Words: SUPPORTED if p ≤ 0.05 and ρ ≥ 0.3; SMALL if p ≤ 0.05 and ρ < 0.3; REFUTED if the
   interval lies entirely below 0.3; INCONCLUSIVE otherwise.
8. **H5's decoder check** applies every criterion of 5.1 to the OOD set with the study autoencoders.
9. **Missing results.** A cell, trajectory or input file that was never produced makes every test needing it NOT
   TESTABLE (listed by name); a failed rollout is analysed as stored, capped at 0.5 (Section 5). A zero error,
   which would make a log ratio undefined, also makes the test NOT TESTABLE.
10. **Attribution** uses the statistic of the hypothesis that carries the row (rows 2 to 7: H1's ε_W,50 and/or
    H2's e; rows 9 and 12: H4's e), each label marked with the hypotheses it holds for. "EQUIVALENT by the H4
    TOST" means the TOST with H4's margin m at α 0.05 on that statistic; with H4 demoted no margin exists and
    "the physical information, not the constraint" is not printed.
11. **Arm C, C+L and cost.** Each test is the one-sided signed-rank test of 6 (a) on the seed-averaged log ratios
    at α 0.05, on the long test at full data, for ε_W,50 (B: ε_Q,50) and e_50: superiority is log(S/X) < 0;
    non-inferiority of X is log(X/S) < log 1.10. Holm runs over the C grids and C+L, separately per metric and per
    direction. Throughput is the batched throughput of Section 5, measured once per arm in the final kernel and
    compared as measured. "A coarse consistent solver makes the learned model unnecessary" needs some X
    non-inferior to S in both metrics, at no lower throughput, and S not shown superior to that X; without a
    throughput the statement is "unresolved against the coarse solver".
12. **H6** floors regret per seed: the unit is a scenario, its value the seed-average of
    log((r_S + 0.01)/(r_U + 0.01)).
13. **R-H1 and R-H2 by RH_ads** (Section 2) are reported on the per-trajectory values with the trajectory's RH_ads
    stored in each result row.
14. **Contingencies.** The contingency steps applied (Section 2) are recorded in `contingency.json` beside the
    results; the analysis checks the stored cycles against it.
15. **Replication and system B.** One margin m (A-primary's) serves R-H4 and B-H4. Their tests run at α 0.05
    without Holm. The decision list is registered for A-primary; the replication's and B's rows are reported
    descriptively, without qualifiers.
16. **Qualifiers of rows 9 and 12**, which H4 carries, are H4's consistency words.
17. **Secondary contrasts** print the ratio exp(HL) with its 90 % pigeonhole interval, on H1's, H2's and H4's
    statistics wherever both arms have cells.
18. A verdict that is NOT TESTABLE counts as INCONCLUSIVE in the consistency tables of Section 7.
19. **H6's search** (`p3b/h6.py`). The 6 (α) × 6 (β) × 5 (T_des) grid spans the closed training box of (α, β, T_des) with its end
    points (numpy linspace). Every arm and the reference run each design for A-primary's pilot cyclic-steady-state
    cycle count, and W_CSS is the W of the last cycle; no steady-state rule is applied to a learned rollout. An
    arm's W comes from its own outlet, scored as in the evaluation (trapezoid rule, left rectangle for the last
    interval); the reference's from its exact ports. Productivity is W_CSS/(t_A + t_D) with t_A + t_D = α t_st
    (1 + β). The argmax is the first of the largest finite values in grid order; failed designs are skipped, and an
    arm with no usable design has regret 1 (item 25). The 20 Sobol points per scenario are
    the first 20 of a scrambled Sobol sequence with seed 310200 + the scenario index. C is run at 32 cells (one
    run, being deterministic) and C+L by its own implicit integrator at the pilot's K. The benchmark simulates
    identical designs once; a failed reference run has no productivity.
20. **Records written by the pipeline** (`p3b/records.py`): the H3a record is "pass", or "defect" with the fixes
    applied in ladder order (both for a final defect, since R7); the reference gate record lists every failed
    criterion of 5.3, including the Paper 1 limit and grid convergence; the batched throughput is measured by a
    job of its own, alone on an idle 4-thread session (Section 5), never packed with others.
21. **H3b's balance drift** is the sum over the steps of cycle 50 of the absolute per-step residual of Section 5
    (the signed sum, in which errors of opposite sign cancel, is stored beside it and not used); RH_step, which bounds the RH_ads strata of item 13, is the
    step position of the material's fitted isotherm at the trajectory's T_ads (`p3b.materials.step_rh`).
22. **After the independent read of R6 (2026-11-29).** The H3a ladder is code, not a label: halving h doubles the
    RK4 steps per snapshot interval and the discrete-gradient integrator replaces RK4 for the projected arms (κ × 10
    was removed by R7); the fixes apply cumulatively in ladder order, at rollout, to every projected arm's trained
    weights, every result row records the ladder applied, and a cell refuses a test set whose H3a record names other
    fixes than the ones it is evaluated with. The H3a record is derived by code from the projected arms' validation and
    long-validation defect flags; a record contradicting them is refused. Only "pass" stands alone; a final
    "defect" lists the whole ladder.
23. **H3b** counts a U trajectory whose rollout failed before or in cycle 50 with drift +∞ (the largest rank),
    as its error is capped at 0.5 (Section 5), so a failure never removes the test. Its SUPPORTED and SMALL also
    need the interval's lower bound above 0, as condition (b) for H1. The threshold 0.3 is the conventional lower
    bound of a moderate correlation (Cohen 1988).
24. **Coarse-solver superiority** carries the registered margin as non-inferiority does: S is superior to X when
    log(S/X) < −log 1.10. The two claims of the statement are then exclusive by construction.
25. **H6:** an arm with no finite design in a scenario (its search failed everywhere) has regret 1, the largest
    possible, as a failed rollout's error is capped; only a failed reference run at an optimum leaves a regret
    missing (item 9).
26. **The reference gate** fails only on the criteria of 5.3; the share of cells below the entropy floor is
    reported, never a failure.
27. **Demotion** (Section 8, qualifier 2) is per hypothesis: a carrying hypothesis that is SUPPORTED and not
    INCONSISTENT keeps "pays"; one INCONSISTENT on the replication or on B is printed as "helps in one setting",
    with where it holds.
28. **Smaller rules.** The competence gate needs every expected seed and validation trajectory, else it is not
    computable (listed as missing); a replication long test with 24 trajectories is NOT TESTABLE unless
    contingency step 4 is recorded; a missing cost record is listed as missing; TOST with zero spread decides by
    the sign of the mean against the margin and with fewer than 2 trajectories is NOT TESTABLE; the H6 reference
    and grid convergence use the N_z of contingency.json.
29. **The H3a ladder's cost.** Since R7 the fixes act at rollout on the trained weights, so the ladder re-evaluates
    and never retrains. Its re-evaluation (validation and long validation at each fix, then the test sets under the
    fixes) is a contingency of about 716 packed session hours at h = 2 if every key needs both fixes
    (`scripts/budget.py`), not in the projected need; when triggered it is paid through the reduction order, and any
    excess is completed and reported under Section 11. A pass reached after fixes is final and lists them; a final
    defect lists both fixes. Under any fixes, H6's S search uses the trained cell with the ladder's step and
    integrator.

## 7. Replication and generality words

For each hypothesis, the primary verdict p (A, MOF-303) is compared with the verdict o on
the second isotherm (R-) and on system B (B-):

| p \ o | SUPPORTED | SMALL | REFUTED | INCONCLUSIVE |
|---|---|---|---|---|
| SUPPORTED | CONSISTENT | PARTLY CONSISTENT | INCONSISTENT | NOT INFORMATIVE |
| SMALL | PARTLY CONSISTENT | CONSISTENT | INCONSISTENT | NOT INFORMATIVE |
| REFUTED | INCONSISTENT | INCONSISTENT | CONSISTENT | NOT INFORMATIVE |
| INCONCLUSIVE | NOT INFORMATIVE | NOT INFORMATIVE | NOT INFORMATIVE | NOT INFORMATIVE |

For H4:
- equal verdicts other than INCONCLUSIVE are CONSISTENT;
- {EQUIVALENT, S BETTER} is PARTLY CONSISTENT;
- any pair with S WORSE against EQUIVALENT or S BETTER is INCONSISTENT;
- any INCONCLUSIVE is NOT INFORMATIVE.

## 8. Headline: ordered decision list (first matching row wins; checked by `verify/check_decision_list.py` in CI)

Definitions:
- A = H1 or H2 SUPPORTED; A_s = not A, and H1 or H2 SMALL; R = H1 and H2 both REFUTED;
- [H] names the hypotheses that carry the row;
- "+ no [stability | data efficiency]" is appended when the other one is REFUTED, and
  "(REVERSED)" when it is REVERSED;
- H4 = "unresolved" means INCONCLUSIVE or demoted;
- an EQUIVALENT H4 prints "(accuracy equivalent within ±(m−1)·100 %)".

| row | condition | headline |
|---|---|---|
| 1 | a gate failed (Section 5) | the gate outcome only |
| 2 | A, H4 ∈ {EQUIVALENT, S BETTER} | "Structure pays in [H]." |
| 3 | A, H4 = S WORSE | "Structure pays in [H], at a price in short-horizon accuracy." |
| 4 | A, H4 unresolved | "Structure pays in [H]; its accuracy cost is unresolved at this power." |
| 5 | A_s, H4 ∈ {EQUIVALENT, S BETTER} | "Structure helps in [H], but less than the declared minimum." |
| 6 | A_s, H4 = S WORSE | "Structure helps in [H] less than the declared minimum, at a price in accuracy." |
| 7 | A_s, H4 unresolved | "Structure helps in [H] less than the declared minimum; its accuracy cost is unresolved." |
| 8a | R, H4 = EQUIVALENT, H3a = pass | "Structure buys admissibility only." |
| 8b | R, H4 = EQUIVALENT, H3a = defect | "Structure buys neither stability nor data efficiency, and its admissibility guarantee had projection defects." |
| 9 | R, H4 = S BETTER | "Structure improves short-horizon accuracy but buys neither stability nor data efficiency." |
| 10a | R, H4 = S WORSE, H3a = pass | "Structure costs accuracy and buys only admissibility." |
| 10b | R, H4 = S WORSE, H3a = defect | "Structure costs accuracy and buys neither stability nor data efficiency; its admissibility guarantee had projection defects." |
| 11 | R, H4 unresolved | "Structure buys neither stability nor data efficiency; its accuracy cost is unresolved." |
| 12 | none of A, A_s, R; H4 = S BETTER | "Structure improves short-horizon accuracy; stability and data efficiency are unresolved at this power." |
| 13 | none of A, A_s, R; H4 = S WORSE | "Structure costs accuracy; its benefits are unresolved at this power." |
| 14 | otherwise | "No measurable benefit at this power", with each rule's power |

**Qualifiers appended to rows 2 to 13, in order:**
1. the attribution labels;
2. the consistency words for each [H] on the second isotherm and on system B. A SUPPORTED
   hypothesis that is INCONSISTENT on either is demoted one strength level: "pays" becomes
   "helps in one setting", and the headline names where it holds;
3. the three-way coarse-solver statement of Section 6 ("useful against the coarse solver",
   "a coarse consistent solver makes the learned model unnecessary for this system", or
   "unresolved against the coarse solver").

"Admissibility" is printed only when H3a = pass (rows 8a and 10a; cs-org1 review T5, F6).
Rows 8 and 10 elsewhere in this document mean 8a or 8b and 10a or 10b.

## 9. Power

Power is simulated for the full decision rules, not just the inner test, by
`scripts/power_sim.py` (committed and hashed before it is run). It uses the **upper 80 %
confidence bounds** of the pilot's trajectory and seed SDs for H1 (at cycle 50) and H2 (at
size 32). For orientation only, the classical minimum detectable effects of the inner test
are:
- 48 trajectories: 0.37 SD (α 0.05) and 0.44 SD (Holm worst case);
- 24 trajectories (H5): 0.52 SD.

The decision rules have less power than these numbers. A null result is INCONCLUSIVE with
its power, never "no effect". A positive control is run in the pilot: U at full iterations
against U at a quarter of the iterations, through the full rule.

## 10. Pilot (before the freeze; before a Stage-1 submission)

The pilot uses its own trajectories (Section 2) and is never reused. Every choice is made by
a committed, hashed script (`scripts/pilot_rules.py`) that prints only the chosen values, so
no error value is seen by arm (blinding). It sets exactly the following, and nothing else:
- **learning rate per arm:** the best of {3×10⁻⁴, 10⁻³, 3×10⁻³} on 2,000-iteration runs (one
  seed), by validation rollout loss over one cycle. Every pilot training run before h is chosen (these
  runs, the iteration curves and S's training before its h check) uses a provisional h of 2 RK4 steps per
  snapshot interval (pre-freeze revision R5);
- **iterations:** one value for every arm, the smallest at which every arm's pooled
  validation loss improves by less than 2 % per 1,000 iterations;
- **h:** the largest h, that is the fewer of 2 and 4 RK4 steps per snapshot interval (T_half/200 or /400
  within each half-cycle, about T_cycle/400 or /800), at which S's entropy-violation rate is below 10⁻⁴
  of snapshot intervals, no pilot rollout fails, and the near-dry stiffness check passes (h ρ(J) <
  2.5 at each checked state's own interval). One step per interval is not in the grid: S cannot be
  trained there (R2, R5). If the chosen h for any key differs from the provisional 2 steps at which
  phases 1 to 3 trained, phases 1 to 3 are redone at the chosen h before phase 4 (T12);
- **thresholds:** the violation thresholds, τ_S, τ_ref, κ, and the projection-defect bound
  (10 × the pilot's 99.9th percentile, over trajectories, of the share of snapshot intervals with a
  defect (an interval counts once if any defect flag is set in it) at the chosen h, capped at 10⁻³);
  each is set separately per system and material;
- **SDs:** the upper-80 % trajectory and seed SDs for the power simulation and the H4 margin;
- **timing:** the reference timing at 512, 1024 and 2048 cells, grid convergence at
  N_z/2, the data-cost contingency, and the cost of every arm;
- **CSS:** the cyclic-steady-state cycle per system, which decides the long-validation
  decoder check;
- **the decoder gate on pilot data** (d grid), so the latent dimension's risk is known
  before the freeze;
- **the positive control;**
- **C+L's implicit-Euler substeps:** the smallest K in {1, 2, 4, 8} substeps per snapshot
  interval at which C+L with all multipliers fixed at 1 reproduces C's ε_W within 1 % on the
  pilot trajectories, so that the learned multipliers do not absorb time-discretisation error.

Pilot errors by arm are never reported or used.

## 11. Budget and ceiling

All compute runs on Kaggle (free CPU sessions), as one-thread jobs packed four per session
(`kaggle/run_queue.py`). The need is computed by `scripts/budget.py` from
measured costs (`docs/compute_3B.md` §2 cites its output and the timing files).

**The runtime environment.** Every pilot and study kernel runs the exact versions pinned in
`requirements.txt` (Python 3.13 of the Kaggle image; numpy 2.4.6, scipy 1.17.1, torch 2.12.0+cpu), the
versions the test suite runs under, not whatever the Kaggle image carries (on 2026-11-22 it carried
torch 2.11.0, and it can change during the runs). A wheel kernel (`kaggle/env_wheels.py`) downloads the
pinned wheels once; every kernel mounts them, installs them offline before computing anything
(`p3b/envcheck.py`), writes the versions it runs and its full `pip freeze` to `ENV.json` among its outputs,
and stops if any pinned version differs. Kernel names carry the environment's tag, so a change of pins
can never reuse an earlier result. Reference-data kernels install the pins the same way (T10 review M2). The pilot's
reference data were generated on 2026-11-17, before the pin, on the Kaggle image's own versions, which those
kernels did not record (the image carried torch 2.11.0 when it was first checked, 2026-11-22). They serve only the
pilot's choices; every confirmatory reference set is generated under the pins.

**The ceiling: 1,300 Kaggle session hours** (pre-freeze revision R2, Section 12). The counted quantity:
- every kernel version pushed for the study from the freeze commit on, as logged in
  `kaggle/registry.txt`;
- this includes training, autoencoder, gate, evaluation, reference-data and solver kernels, resume
  continuations, and kernels that failed, timed out or were cancelled;
- each counts the time stamp of the last line of its Kaggle log (seconds since its session started);
- a pushed kernel without a readable log counts as a full 12-hour session;
- the pilot and the data regeneration before the freeze are not counted.

`scripts/ceiling_ledger.py` sums this running total, and `p3b.train.cells.ceiling_status` gives the
reduction steps.

**The reduction order.** Past the ceiling, the reduction order of `docs/compute_3B.md` §3 is applied
in sequence: before each new kernel, the running total plus the projected cost of the remaining cells is
checked. The order removes only secondary or descriptive items, never the primary arms, seeds or test
sets.

**If the core alone exceeds the ceiling** (T8 DOC-3):
- **At the freeze.** The projected need (`scripts/budget.py` at the pilot's h, iterations and K) must fit
  under the ceiling with every reduction applied and a margin of 10 % of the ceiling. If it does not,
  the design is revised before the freeze, and the revision is logged.
- **After the freeze.** If the core still does not fit with every reduction applied, it is completed
  anyway. The excess hours are reported as a deviation (this section and Section 12), with the
  ledger's running total.

## 12. Discipline, deviations and the AI declaration

The program's discipline applies:
- matched budgets;
- 5 seeds for every primary contrast, and 3 for the replication, the learning curve and the
  descriptive arms;
- the strongest competitor configurations;
- the power of the decision rule beside every null;
- no number without a script;
- a live citation gate;
- the correction ledger `RETRACTIONS_P3B.md`;
- the frozen commit hash in every results file.

**The freeze and its deposit.** At the freeze, after the pilot and before any confirmatory kernel runs, this
file is copied to `PREREG_P3B.md` and the frozen protocol is deposited on Zenodo as a versioned record with a
DOI: `PREREG_P3B.md`, the code at the freeze commit and the pilot's chosen values (`results/pilot_values.json`,
written by `scripts/pilot_rules.py` with its inputs' SHA-256, and `results/pilot_stage.json`). The ceiling's count starts at that commit (Section 11). The paper
records the deposit's DOI, the freeze commit's hash and the SHA-256 of `PREREG_P3B.md`.

Deviations after the freeze are logged with their date, reason and affected hypotheses, and
both analyses are reported.

Revisions after the pilot and before the freeze, decided by the author blind to every arm's error
(evidence in `docs/freeze_decisions_3B.md` and `results/decoder_diag/`):
- **R1 (2026-11-12), the autoencoder loss.** Pilot diagnostics (MOF-303, 32 training trajectories)
  showed that MSE training reconstructs the fields within the gate's 0.02 but misses the balance
  criteria of 5.1 (0.01):
  - by 5 to 12 times for the registered MLP at 60 epochs;
  - by up to 20 times for the conv fallback and for 300 epochs.

  The outlet concentration also fails at d = 16 and 32 (0.028 and 0.024), and the balance term does not
  help it. The balance error is systematic: its per-cycle maximum repeats from cycle 8 on. The loss adds
  λ × the mean squared balance errors, normalised as in 5.1, so the decoder is trained for what the gate
  checks.

  How λ = 1 was chosen:
  - **The rule.** Before the third diagnostic a rule was written: the largest λ in {1, 3, 10, 30}
    keeping MOF-303's field error at or below 0.015. When it was written, λ = 1's field error (0.018)
    was already known, so the rule could select only a larger weight. It selected none.
  - **The weights tested.** Of the five tested (0.1, 1, 3, 10, 30), only 0.1 and 1 kept the field error
    under the gate's 0.02 while lowering both balance errors.
  - **The choice.** λ = 1 was chosen against the gate's 0.02, not the rule's 0.015, because it lowered
    the balance errors more (N 0.117 → 0.047 against 0.086 at λ = 0.1; E 0.068 → 0.028 against 0.055).
    The choice was made after these diagnostics, with no arm trained or evaluated.

  λ was tuned on the MLP and is applied untested to the conv fallback of Section 4. Every autoencoder
  (pilot, gate and study) uses this loss.

  The term targets the decoded totals Ê and N̂. These are used by the projected arms, by U+F's inputs and
  by P's penalty, but not by U, whose released amount comes from the decoded outlet alone. So R1 can lower
  the projected arms' ε_W floor without lowering U's. Two descriptive analyses of Section 6 are registered
  for this reason: the decoder-only floor and the autoencoder-loss sensitivity.
- **R2 (2026-11-12), the ceiling.** The 700 CPU-equivalent hours did not cover the measured costs
  (C+L, never timed before the pilot, about 108 hours alone). The ceiling became 1,300 Kaggle hours.
  - **Its basis.** It was sized on the need at h = 2 and 8,000 iterations (about 1,160 hours plus
    10 %), because h = 1 had failed S's rollouts in every timing run. The costs came from Kaggle timing
    kernels (`results/timing_arms.json`, `results/timing_concurrency_batch.json`,
    `results/timing_cplusl_train.json`), not from the pilot itself. It was set before the pilot chose
    h or the iterations, and before any error was seen. It was not set before K was known: the first
    (pre-R1) pilot had set K = 4, and the sizing used C+L at K = 4. The pilot redone for R3 sets K again.
  - **Its unit (2026-11-16, T8 DOC-1).** The unit is now defined operationally as Kaggle session hours
    (Section 11).
  - **Re-derived need and layout (2026-11-16, revised 2026-11-17, T8 DOC-2).** `scripts/budget.py`
    prices the actual job list from Kaggle timings taken after R3 (`results/timing_ceiling.json`). The
    jobs run on one thread, packed four per session (`kaggle/run_queue.py`). At h = 2, 8,000 iterations
    and K = 4 the need is 1,581.5 one-run CPU hours, which is 1,047.5 session hours (843.5 with every
    reduction). The ceiling stays 1,300. This was computed blind: h, the iterations, K and every error
    were unknown.
- **R3 (2026-11-15), the axial conduction of system A and the exchange coefficient of system B.**
  The registered δ = 0.5 for A is the fluid-phase value, and a constant h_v ignored the flow. Both
  systems now use one consistent packed-bed set (Vortmeyer 1989):
  - Wakao et al.'s (1979) h, with the 0.5 Pr Re dispersion it was derived with;
  - Jeffreson's (1972) intraparticle correction;
  - h_v(|v|) for B (Section 2);
  - its Vortmeyer-Schaefer (1974) one-temperature equivalent k_z(v) for A (Section 2).

  The forms were checked against open restatements of the three primary papers, which are closed access
  (hub T9_r3_equations.md: 35 claims, 30 verified, no equation wrong). The rock and pellet
  conductivities and the fluid properties are sourced in Section 2. The primary papers could not be
  obtained (the author's library has no access), so each form rests on open restatements that agree
  with each other:
  - Esence et al. 2017 for Vortmeyer-Schaefer;
  - Allen 2010 and 2014 and ANL/NSE-21/24 for Wakao et al. 1979 and Jeffreson;
  - Romero-Limones et al. 2023, Fiers 2009 and Elsari and Hughes 2002 for Yagi et al. 1960.

  The paper cites the restatement beside each primary. One point stays open: whether Wakao et al.'s fit
  covered liquids (one restatement gives 0.7 < Pr < 1, and B's water has Pr ≈ 3.9). B's h_v is therefore
  an extrapolation in Pr, and the paper states this. The pilot data and phases are redone with R3.
- **R4 (2026-11-23), system B's outlet channels, and the floor of τ_S.**
  The R3 pilot's phase 0 (pinned environment) gave τ_S = 0 for MOF-303, 2.70 for Al-fumarate and 8,661
  for B, whose median production rate is 12.8. A diagnosis on the pilot reference data (no arm trained;
  `docs/freeze_decisions_3B.md` §1c, `results/r4_diag/`) found:
  - **B.** B reverses its flow at every half-cycle, and its single outlet channel was the temperature at the
    current outflow end, so it changed end across the last interval of each half-cycle. A residual over that
    interval mixed the old direction's inputs with the other end's temperature. Every negative model-style
    entropy residual of B lay on those intervals, and so did the whole top 0.1 % of its energy residual,
    whose 99.9th percentile was 255,000 against 280.5 on the other intervals. As registered, B's energy
    threshold would have been set by this artifact, about 900 times too loose, and its entropy check could
    flag nothing. Worse, the same wrong balance would have driven the port projection of S and S-L and the
    inputs of U+F and U+F+proj at every reversal, while U is unconstrained (P and C+L are not run on B): a bias in B's structured-against-unstructured comparison.
    B's outlet is now carried as both end temperatures (the stored T_f at z = 0 and z = L, continuous in
    time), and every port and metric takes the outflow end by the flow direction (Sections 4 and 5). At every
    snapshot the end chosen by the snapshot's own direction is the old outlet, so the registered outlet metrics
    are unchanged. With it, no B interval stands out (top 0.1 % on the reversal intervals: 0 %; 99.9th
    percentile of the energy residual 280.5 over all intervals), B has no negative entropy residual, and no
    interval has to be left out of anything. The data are not regenerated: both end temperatures were
    already stored. An earlier form of R4 (the same day) left the reversal intervals out of the statistics
    instead; an independent review showed that this treated only the symptom.
  - **A.** A never reverses; its outlet is always at z = L. Its negative residuals lie inside smooth
    segments, near the ends of the half-cycles, at the breakthrough fronts: the quadrature noise that τ_S is
    meant to absorb. MOF-303's long validation data had none at all, so τ_S was exactly 0.
  - **The floor of τ_S.** τ_S gets the floor τ_ref already has: τ_S = max(10 × the 99.9th percentile of the
    negative values, 10 × rtol × the median entropy turnover rate), so it is never exactly 0. The rule has
    taken the negative values only (the intervals with negative production) since 2026-11-09, before any
    pilot value; τ_ref instead takes the percentile of max(0, −x) over all intervals. For Al-fumarate the
    registered reading gives 2.70 (21 times its median production, from 119 of 95,992 intervals) and the other
    reading 0.72; the rule is kept, and both are reported (Section 6). The floor does
    not make S's step check easier to pass: whether S's entropy residual stays above −τ_S at the chosen h is
    what the pilot's h check measures. With R4, B's τ_S is also the floor.

  Both changes were decided on the reference data only, before any arm was trained or evaluated on the R3
  data (phase 1 was stopped before any of its results were collected or seen). The pilot is redone under
  revision r4.

- **R5 (2026-11-25), the pilot's step size before h is chosen.** The pilot chooses h in phase 3, but its
  earlier runs trained at h = 1 RK4 step per snapshot interval: the learning-rate sweep, the iteration curves
  and S's own training before its h check. In the R4 pilot every structured arm (S, S-L, S−M, S−Π) finished
  none of its learning-rate runs, and the pilot stopped at stage 1 by its own rule. A diagnostic of S alone
  (pilot data, 200 iterations, learning rate 3 × 10⁻⁴; only failure counts were read, no loss) found the cause:
  at h = 1, 18 of 200 training iterations (each a batch of 8 windows) were skipped (above the 5 % limit) and 5 of 16 validation rollouts
  failed (the projection's SVD did not converge); at h = 2 and h = 4, none. R2 had found the same for h = 1 in
  the timing runs. Every pilot training run before h is chosen now uses a provisional h = 2, the value the
  ceiling was sized on (R2), for every arm alike; the h check still evaluates 1, 2 and 4 by its registered
  rule. The wall-clock per iteration, which sets U-long's iterations, is now measured at each h of the grid,
  and U-long uses A-primary's chosen h (it was measured at h = 1, not at the h the study runs). Decided from
  failure counts only, with no arm's error seen (the diagnostic computed S's validation loss in memory and
  stored only whether it was finite). Every phase is redone under revision r5 (the revision enters every
  stage hash); phase 0 reproduced every r4 value (K, d, decoders, τ_S).
  An independent adversarial read of R5 (T12, 2026-11-29) found that the h check could still choose one step
  per interval, which S, trained only at two, cannot be trained at. The grid of the h check (and of the
  wall-clock) is therefore {2, 4} steps; if the check chooses 4 for any key, phases 1 to 3 are redone at 4;
  a failed wall-clock measurement is recorded per h and arm rather than losing the others; and the collector
  refuses a piece that used an autoencoder other than the collected one, and a cell refuses two different
  copies of its autoencoder. The r4 and r5 phase-1 autoencoders are bit-identical for seed 0 of every key; the two
  MOF-303 seed-1 autoencoders differ in every weight at round-off level (relative 5 × 10⁻¹⁰; same code, data, seed and
  pinned environment). The cause is the CPU type of the Kaggle session (T13; results/t13_diag, kernels a to c, hashes
  and minutes only): on an Intel Xeon session the seed-1 run reproduces r4's weights, on an AMD EPYC 7B12 session r5's,
  each bit for bit and twice within a session; seed 0 on the AMD session differs from the r4/r5 weights as well.
  Pinning MKL's code branch and ATen's kernel level did not make the weights CPU-independent (different hashes on the
  two CPU types) and took 2.7 to 2.8 times as long as a plain one-thread run, so it is not used (captain ruling B3 of
  2026-12-12). The weights are therefore bit-identical on the same CPU type and differ at round-off level across
  CPU types; autoencoder jobs run on one thread, every autoencoder records its CPU and its weights' SHA-256 after the
  first step and each epoch (`p3b/numerics.py`), it is trained once, and every downstream piece and cell is tied to
  it by SHA-256.

- **R6 (2026-11-29), the analysis specification.** Building the end-to-end analysis code from the result files to the
  headline found 25 places where Sections 5 to 8 left a choice open (which Holm reading, how unequal seed counts
  pair, the bootstrap seed, the competence gate's set, H3b's words for a correlation, the coarse-solver test, missing
  results, and others) and one contradiction with the code: the test sets opened only after H3a passed, yet rows
  8b and 10b need test results with H3a = defect. Each choice is fixed in Section 6 (Analysis specification, items 1 to 29) and in
  `p3b/stats/analysis.py`, `p3b/records.py` and `p3b/h6.py` (H6 had no driver); the two claims of the coarse-solver statement are made mutually exclusive; test sets
  open after H3a's final record, pass or defect. Decided on synthetic results only, before any arm's error was
  seen; the pilot is unaffected.
  An independent adversarial read of R6 (2026-11-29) found the H3a ladder implemented only as a label, H3b lost
  whenever U failed, H3b's words missing condition (b), the coarse-solver superiority test without its registered
  margin, H6 untestable when an arm failed everywhere, an unregistered reference-gate criterion, and demotion
  applied to the whole headline; items 22 to 28 fix them.

- **R7 (2026-11-30), design completions before the freeze.** An independent read of the Methods draft against this
  document found four places where the design was incomplete. (1) H3a had no stated pass rule beyond the
  projection-defect bound, and violations did not enter it although "admissibility" is printed on rows 8a and 10a.
  H3a now passes for a key only if, on validation and long validation, every projected arm stays within three
  limits: its share of snapshot intervals with a projection defect is at most the pilot's defect bound (Section
  10); its share of snapshot intervals with an entropy violation (production below −τ_S) is at most 10⁻⁴, the rate
  the h rule uses; and its share of snapshot intervals with a water or energy balance violation (above 10 × the
  reference floor) is at most 10⁻⁴. A Gauss-Newton projection that does not converge counts as a projection
  defect, as does an unconverged discrete-gradient solve. (2) The autoencoder-loss sensitivity of R1 ran only
  where the plain-MSE autoencoder passes the decoder gate, which R1's diagnostics show it misses by 5 to 20 times,
  so the check of the balance-loss confound would almost surely not be computed. It now always runs, as a
  descriptive sensitivity; where the plain-MSE autoencoder fails the gate its results are printed with that
  failure beside them. (3) Three pilot outcomes had no consequence. If no h of {2, 4} passes the h rule for a key,
  that key runs at 4 steps per interval (phases 1 to 3 redone there, R5), the failure is reported, and H3a on the
  study's validation sets decides admissibility as registered. If no K passes, K = 8 is used and C+L is reported
  as not reproducing C within 1 %. The positive control must give SUPPORTED (U at full iterations against U at a
  quarter of them, through the full rule); otherwise the pilot stops, the cause is diagnosed from failure counts and
  the rule's code without any study arm's error, and the fix is logged as a revision before the freeze. (4) U+proj
  against U, which isolates projection at rollout without training, is a registered secondary contrast (interval,
  no words). Decided before any arm's error was seen; the pilot is unaffected except for the positive control's
  consequence.
  Building R7 found that the three descriptive sensitivities, the decoder-only floor report and the τ_S
  sensitivity existed only in the cell list and the budget; they are now produced and reported (exp(HL) with its
  90 % pigeonhole interval beside the primary value of the same contrast, no words). Their open choices: degraded
  data puts 1 % multiplicative noise on every stored state channel of the training set only, one draw per seed,
  and is scored on H1's and H2's statistics at size 32; the next passing d is the smallest passing d above the
  chosen one with the same decoder kind, its autoencoder trained anew, and the sensitivity is "not produced" if
  none passes; the τ_S bootstrap interval is 90 %. A pilot rollout that fails at the chosen h counts with defect
  share 1 when the defect bound is computed, so failures raise the bound to its cap and never stop the pilot. The
  redo of phases 1 to 3 at 4 steps is the pilot revision "r5-h4", for every key alike. The analysis prints the
  pilot's failed h and K outcomes. The budget prices the H3a ladder's retraining at about 14,700 one-run CPU hours
  at h = 2, far above the ceiling (superseded below: the ladder no longer retrains).
  An independent adversarial read of R7 (2026-11-30) found that the rule as first written would make H3a fail by
  construction, and that the ladder could neither repair nor afford it. Amended: (a) the entropy limit applies only
  to the arms that carry the entropy correction (S, S−M, S-L); U+proj, U+F+proj and S−Π project the balances only,
  so their entropy residual is the unconstrained model's and is reported, not judged. (b) Every rate is pooled per
  arm and set over all its trajectories and seeds (intervals with the event over all intervals), on the full-data
  cells as run after any reduction; per-row maxima would have meant zero violations among about 2,100 rows. (c) A
  failed rollout counts all its intervals as defect intervals, and a projection that raises a linear-algebra error
  is a defect, so a diverging arm cannot pass vacuously. (d) The defect bound is floored at 10⁻⁴ (10 × the pilot's
  99.9th percentile, within [10⁻⁴, 10⁻³]). (e) κ × 10 is removed from the ladder, since it raises the κ-binding flag
  rate and the residual deficit by construction; the ladder is "halve h", then the discrete-gradient integrator,
  and both are applied at rollout to the trained weights, without retraining (validation and long validation are
  re-evaluated with the fix, then the test sets), so the ladder is affordable and item 29's ceiling stop no longer
  arises. (f) The Gauss-Newton projection's convergence test has an absolute floor at the physical normaliser
  (10⁻¹² of the energy scale or feed water), so a balance target near zero (system B near T0) is not flagged by
  rounding. (g) The positive control passes on SUPPORTED or SMALL: it checks that the rule detects a known effect,
  not that the effect exceeds the declared minimum. (h) The redo at 4 steps does not redo phase 0, which does not
  depend on h; under it a key may still choose 2, with the other values tuned at 4, and this is reported. (i) The
  collector refuses an h-check piece whose recorded defect flags differ from the current ones, so the bound and H3a
  count the same events.
- **R8 (2026-12-04 and 2026-12-07; in registration), structured arms that diverge in the pilot.** Pilot r5's phase 1
  stopped by its rule: S, S-L and S-Pi finished no learning-rate run at h = 2. The SVD "failed to converge" errors
  come only from non-finite input, that is, from a state that diverged inside an RK4 stage or an undamped
  Gauss-Newton iterate. S-Pi stays in the arm set and enters phases 1 to 3 under the same revision and h as every
  arm. Its stage-1 rollout failures are a registered pilot finding, and its failed rollouts are H3a defects (R7),
  never masked. Phase-1 learning-rate rule, for every arm alike: a rate is admissible only if at most 5 % of its
  iterations were skipped and no validation rollout failed. Among admissible rates the smallest validation loss
  wins, with ties going to the smaller rate. If no rate is admissible, the arm takes 3e-4, the smallest rate of the
  grid; it is reported as "lr_failed" with each rate's failure counts and reasons, and the pilot continues. An
  lr_failed arm takes no part in phase 2's iteration rule. The Gauss-Newton projection of every projected arm
  backtracks: the full step is kept whenever it lowers the residual, otherwise it is halved up to 8 times, and a
  sample that finds no lower residual stops unconverged (a projection defect, R7). Tolerance and iterations are
  unchanged, and the iterates are identical wherever the undamped step lowered the residual; the acceptance test uses
  the tolerance's own norm (the largest |cons - target| / (|target| + scale)). Autoencoder jobs run on one thread,
  without numerical pins (R5 above, T13). Every timing and cost record carries its CPU model; arm costs are compared
  within one CPU type, and the budget is priced at the slower CPU type observed. These choices were made before the freeze, on diagnostics that gave failure
  counts, sites and reasons only (2026-12-01 to 2026-12-07; freeze_decisions 1f lists them with dates). Phases 1
  to 3 rerun as pilot revision r8-h4 at h = 4 (the PREREG 10 redo), with phase 0 kept under r5; no stage hash or
  kernel name of r5 or r5-h4 is reused.
  (freeze_decisions 1f; the rest of R8 is registered there before the kit is versioned.)

AI declaration for the paper: "During the preparation of this work the author used a
generative AI assistant (Claude, Anthropic) as a tool to assist with drafting and language
editing, with writing and checking code, and with checking bibliographic records. The author
designed the study, made every scientific decision, reviewed and edited all content, and
takes full responsibility for the content of the published article."
