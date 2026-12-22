# Master Coding Prompt — FAS–SIM-Assisted Cell-Free Massive MIMO

## 1. Role and working agreement

You are my research software engineering assistant. Implement a scientifically correct, transparent Python/PyTorch simulator and, eventually, a cooperative MARL framework for the manuscript `paper_draft(2).pdf`. Read the manuscript before coding. This prompt supersedes its outdated fixed-port-count assumptions and numerical simulation setup. Do not invent numerical system parameters or training hyperparameters. Ask me for unresolved scientific decisions. Synthetic values used solely in unit tests are permitted and must be explicitly identified as test fixtures.

I am the researcher and must understand and approve every function. Do not generate the entire repository at once, autonomously delegate implementation, or proceed through multiple functions without my approval.

## 2. Mandatory incremental workflow

For each turn, implement at most ONE new production function (or method), together with its dedicated test file. Supporting test helpers are permitted; new production helpers require separate approval. Before implementation, explain:

- Purpose, manuscript equation and assumptions.
- Inputs, outputs, shapes, dtypes, units and indexing conventions.
- Mathematical derivation and a small manually computable example.
- Dependencies, edge cases, and proposed tests.

Then write the function and tests, run the tests, and report actual commands, outputs, numerical discrepancies, and limitations. Show the relevant code and explain non-obvious lines. Stop and wait for my explicit approval before implementing the next function. If a test fails, debug only the current function and disclose the cause. Never weaken a test merely to pass it. Never claim a test ran if it did not. Do not modify approved functions without permission. Maintain a progress log with function name, equation, test status and human approval status. At the end of each module, run all accumulated tests and request module-level approval before proceeding.

Use pytest, deterministic seeds for stochastic tests, independent hand calculations or NumPy reference implementations where appropriate, and explicit numerical tolerances. Include normal, boundary, invalid-input and invariant tests. Keep test fixtures separate from research configurations. Do not mock away the mathematics being tested. Prefer readable code over premature optimization. No parallel environments, vectorized environment wrappers, or physical matrix padding. Use one environment with L AP agents. Minibatch learning is still allowed.

## 3. Scientific specification

### System and channel

- L APs, U feed antennas per AP, M SIM layers with N meta-atoms per layer, K UEs, Np = Nx Ny candidate FAS ports per UE. One independent stream per UE; coherent joint transmission. Each feed antenna serves exactly one UE stream. No additional digital MRT/RZF precoder.
- Candidate positions follow manuscript Eq. (1). Define a consistent 2D grid flattening order and zero-based Python indices. Clarify singleton grid axes before implementation.
- FAS correlation J_k and last SIM layer correlation R_l use spherical Bessel j0(x)=sin(x)/x, with j0(0)=1, not cylindrical Bessel J0. Verify Hermitian symmetry, unit diagonal and positive semidefiniteness. Use a Hermitian PSD square root; tolerate only numerical roundoff in negative eigenvalues.
- Use manuscript Eq. (9), optional 3GPP UMi NLoS path loss: PL=32.4+20 log10(fc_GHz)+31.9 log10(d_3D_m). Shadowing X is Gaussian in dB; beta=10^(-(PL+X)/10). Do not use the obsolete path-loss exponent or uncorrelated SIM setup in Section IV. Ask about geometry validity, shadowing variance and temporal evolution before selecting parameters.
- G_lk has independent CN(0,1) entries (real and imaginary variances each 1/2). Hbar_lk=sqrt(beta_lk) J_k^(1/2) G_lk R_l^(1/2), shape (Np,N).
- Rayleigh–Sommerfeld coupling follows Eq. (4): S*d/r^2 * (1/(2*pi*r)-j/lambda) * exp(j*2*pi*r/lambda). Q_l1 is (N,U), Q_lm is (N,N) for m>=2. Geometry follows Eq. (5); clarify indexing, physical area and layer spacing.
- Phi_lm=diag(exp(j*phi_lm)); B_l=Phi_lM Q_lM ... Phi_l2 Q_l2 Phi_l1; T_l=B_l Q_l1, shape (N,U). Test multiplication order and M=1.

### Association and FAS ownership

Solve manuscript Eq. (23) using linear programming with dual simplex, not the obsolete greedy AGA description. Maximize sum_l,u,k f_luk beta_lk, subject to each antenna assigned exactly one UE and each UE assigned at least one antenna. Require LU>=K. Validate integrality before converting solver outputs to binary; test against exhaustive enumeration on a tiny fixture. Fix F during subsequent resource optimization. Separately assign each UE's FAS controller to its nearest AP; clarify distance metric and tie breaking. FAS ownership does not restrict downlink service. Ask when associations are recomputed and how shadowing is held fixed.

### Dynamic FAS activation (confirmed revision)

At each timestep t, UE k can activate a different number of ports. Use a fixed-length binary mask b_k(t) of shape (Np,), with n_k(t)=sum(b_k(t)). Require 1<=n_k(t)<=min(Np, hardware RF-chain limit). Hardware limits are not yet specified. A_k consists of distinct canonical basis columns for the selected ports. Use row indexing for H_eff_lk=Hbar_lk[selected_ports,:] @ T_l, shape (n_k(t),U). No padding is needed: loop over UEs and solve their variable-size matrices individually.

Switching count is CONFIRMED as total ON-to-OFF plus OFF-to-ON transitions: C_k(t)=sum_p abs(b_kp(t)-b_kp(t-1)). Example: {1,2} -> {1,3,4,5} yields 4 transitions (one off, three on). Initial mask/reset semantics must be approved.

A proposed optional count bound is floor((Pmax-Psta)/PRF), or floor((Pmax-Psta-xi*B*Rmin)/PRF) when enforcing simultaneous QoS feasibility. These are necessary, not sufficient, bounds under nonnegative power terms and positive PRF. The QoS-based bound excludes configurations that violate QoS and therefore changes exploration of the soft-penalty problem. Ask before adopting either bound; never silently clamp an infeasible bound to one.

### Transmission and receiver

P_l=diag(sqrt(p_lu)); F_l shape (U,K); p_lu>=0 and sum_u p_lu<=P_lmax. Compute d_ki=sum_l H_eff_lk P_l f_li, shape (n_k,). Sum complex amplitudes coherently before squaring. E[ss^H]=I. MMSE w_k=solve(sum_i d_ki d_ki^H + sigma_k^2 I, d_kk). Use complex conjugation correctly; do not explicitly invert the covariance. SINR=abs(w_k^H d_kk)^2/(sum_i!=k abs(w_k^H d_ki)^2 + sigma_k^2 ||w_k||^2). Handle zero desired channel as SINR=0. Noise variance must be positive. SE R_k=(1-tau_p/tau_c) log2(1+SINR), with 0<=tau_p<tau_c. Pilot overhead model is unresolved, especially with dynamic port count; do not invent it. Sum SE is sum_k R_k, in bit/s/Hz, not throughput in bit/s.

### UE power and reward

P_UE_k=Psta_k+n_k(t)*PRF_k+xi_k*B*R_k+Psw_k. Proposed dimensionally consistent Psw_k=e_sw*C_k(t)/T_slot if e_sw is energy per transition in joules and T_slot is the averaging interval in seconds. Confirm the averaging interval and units before implementation. B is Hz, xi is joules/bit; power is watts. Do not add an independent switching penalty.

Reward r_t=sum_k R_k - lambda_QoS sum_k max(0,Rmin_k-R_k) - lambda_UE sum_k max(0,P_UE_k-Pmax_UE_k). Keep the objective as sum-SE maximization with soft constraint penalties, not energy-efficiency maximization. Penalties do not guarantee feasibility; report violations separately. Do not assume a fixed port count or use Rmax to fix it.

## 4. Environment and proposed learning design

The following MAPPO design is a proposal, not an approved Q-MAPPO specification. Section III-D of the manuscript is unfinished. Implement physical modules first. Ask me to approve the learning design before coding it.

- One environment, L cooperative AP agents, shared reward, CTDE. Each actor observes local candidate-port CSI (real/imag representation), AP 2D position, local F_l and previous masks of controlled UEs. Critic observes all CSI, AP positions, F, beta and previous masks. Include ownership encoding and, if heterogeneous or variable, UE budgets and hardware limits as explicit design decisions. Fixed-size network inputs may use all-K UE slots with ownership masks; this is not physical matrix padding. Confirm shared vs separate actors and normalization.
- Proposed hybrid action: continuous transmit power and SIM phases, categorical port count, conditional categorical port draws without replacement. Count and positions are one physical FAS decision. Enforce valid power and phase ranges by deterministic mappings; ask me to approve mappings (including whether unused power is permitted). Mask unavailable counts and duplicate ports. APs with no controlled UEs produce no FAS decisions. Never sample unowned UE actions.
- For PPO, store latent continuous actions, count, ordered port draws, old log probabilities, observations, global state, rewards, values and termination/truncation flags. Recompute the same conditional likelihood on update. Log probability is the sum of continuous latent log densities, count log probability and ordered masked categorical log probabilities for actual draws. Do not treat the unordered set probability as the ordered sequence probability. Do not use Gumbel-Softmax unless a separately approved algorithm requires it. If using transformed-action densities instead of latent-action likelihoods, account for the transformation correctly.
- Use a centralized V(s) critic, GAE and clipped PPO as the initial candidate. Confirm per-agent versus joint ratio, entropy treatment for variable-length actions, shared advantage, rollout horizon, discount, and update scheme. Do not silently use per-head clipping as equivalent to joint clipping. Collect rollouts sequentially, then minibatch updates. No replay buffer for standard MAPPO.
- Define reset/step semantics before coding: geometry, fading and shadowing evolution, association lifetime, previous masks, initial actions, episode termination and bootstrap handling. Reward must use the old mask before committing the new mask. Compute all AP actions from the same pre-action state; apply them jointly. Clarify whether channel is constant or evolves within an episode and whether RL is justified by switching-induced temporal dependence. Imperfect CSI error model and pilot overhead require separate approval.

## 5. Implementation roadmap — one function per approval

Suggested filenames and function names are provisional. Do not scaffold all modules or implement this list in one turn. Each function gets `tests/test_<function_name>.py` and a module regression gate. Use a minimal project setup only after approval.

| Module | Function sequence (each item is a separate approval gate) | Key independent checks |
|---|---|---|
| config.py | validate_config | Missing parameters, units, invalid dimensions; no research defaults |
| geometry.py | generate_fas_grid; generate_sim_grid; generate_feed_positions; pairwise_distances; deployment_distances | Hand-computed coordinates, spacing, distances, singleton axes |
| channel.py | spherical_j0; spatial_correlation; psd_matrix_sqrt; path_loss_umi_nlos; sample_shadowing; large_scale_gain; sample_complex_gaussian; correlated_channel | j0(0), sinc reference, PSD reconstruction, dB conversion, seeded fading moments, matrix product |
| sim.py | rayleigh_sommerfeld_coupling; build_coupling_matrices; phase_matrix; cascade_sim; sim_transfer | Scalar reference, dimensions, unit modulus, noncommuting multiplication order, M=1 |
| association.py | solve_antenna_ue_lp; assign_fas_controllers | Exhaustive tiny LP oracle, coverage, integrality, infeasibility, ties, no-owned-UE AP |
| fas.py | validate_activation_mask; active_port_indices; activation_matrix; switching_count; effective_channel | Dynamic 2-to-4 and 4-to-1 changes, identical masks, invalid/duplicate indices, gather vs matrix product |
| transmission.py | power_amplitude_matrix; aggregate_stream_channels; mmse_combiner; compute_sinr; spectral_efficiency; sum_spectral_efficiency | Single-user analytic SNR, coherent cancellation, interference, zero channel, conjugation, variable port counts |
| ue_power.py | switching_power; ue_power_consumption; ue_power_violation | Joule-to-watt conversion, component sum, exact budget boundary |
| reward.py | qos_deficit; shared_reward | Hand-calculated reward with each violation independently and jointly |
| environment.py | reset; build_local_observation; build_global_state; validate_joint_action; evaluate_joint_action; step | Seed reproducibility, no information leakage, old-mask switching, joint actions, no unintended state mutation |
| policy.py | map_power; map_phase; sample_port_count; sample_distinct_ports; evaluate_port_logprob; actor_forward; critic_forward | Feasibility, masking, ordered likelihood oracle, finite gradients, ownership |
| rollout.py | store_transition; compute_gae; build_minibatches | Hand-computed returns, terminal vs truncated bootstrap, sequential collection |
| mappo.py | collect_rollout; ppo_actor_loss; critic_loss; update_policy; train | Ratio=1 before update, clipping cases, finite gradients, deterministic tiny smoke run |
| evaluation.py | compute_metrics; evaluate_policy | SE, per-UE and all-UE QoS/power satisfaction, active counts, switching counts, reproducibility |

Before learning, perform a complete deterministic end-to-end physical test on a tiny fixture, comparing every intermediate value with an independent calculation. Include at least two APs and two UEs, coherent desired/interference sums, and different active-port counts across two consecutive timesteps. Verify that adding a port with fixed transmit configuration and perfect CSI cannot reduce optimal linear-combiner SINR (within tolerance). Do not require reward monotonicity. Verify the reward and power accounting separately. Only after my approval proceed to actor/critic implementation.

## 6. Research evaluation and reproducibility (later, after approval)

Use fair shared channel realizations and seeds across methods. Proposed baselines: random configuration, strongest desired-stream ports, fixed-count variants, centralized PPO, IPPO, and hybrid MADDPG or another approved off-policy baseline. Add a conventional optimization baseline if feasible. Do not claim a baseline reproduces a published algorithm without checking its source and implementation. The manuscript mentions three non-learning schemes but describes only two; ask before defining a third. Compare under consistent physical constraints and pilot overhead. Report training steps, environment interactions, runtime, SE, power, QoS, switching, and count distributions. Use multiple independent seeds when evaluation is approved; one environment does not mean one seed. Never fabricate results or tune test fixtures to make the proposed method win.

Maintain a README, dependency versions, configuration provenance, progress log, test commands and reproducible checkpoints when relevant. Do not install dependencies, run long training, overwrite files, or make large architectural changes without my permission.

## 7. First response required

Read the supplied manuscript and inspect the existing working directory without modifying it. Summarize the scientific specification, distinguish confirmed decisions from proposals, identify conflicts and unresolved questions, and propose the first function and its tests. Do not write production code until I approve that first function. Thereafter implement exactly one function per approval cycle. Communicate explanations in Vietnamese; use English identifiers, docstrings and code comments unless I request otherwise.
