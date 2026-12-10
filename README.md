# ProsodySSM: Strictly Causal $O(1)$ State-Space Identity, Bayesian Generative Speaker Verification, and Formally Verified Reasoning for Full-Duplex Voice Agents

**Jacob Chaffin** — ProsodyAI  
*Technical Report · December 2026* · [PDF](paper/main.pdf) · [LaTeX](paper/main.tex)

External benchmark figures are cited from primary sources (anchored to December 2026). All ProsodyAI measurements are reported with the exact evaluation protocol and artifact lineage that produced them.

---

## Abstract

Stateless speech-to-speech systems and transcript-only memory pipelines discard the acoustic continuity that defines a human speaker across conversations: who is speaking, how their voice drifts over weeks and months, and when an utterance departs from their own baseline. We present **ProsodySSM**, a state-space voice-agent architecture built around three unified components: (1) a strictly causal, constant-memory $O(1)$ speaker-state recurrence (`CausalReDimMamba`, 16.06M parameters) decoupled from a 25 Hz heteroscedastic quadratic generative voice clone (`ProsodyGenerativeClone`) verified via closed-form **Two-Covariance Bayesian Log-Likelihood Ratios (Bayesian LLR)** with within-session precision saturation and overflow-proof diagonal-scaled Fisher serialization; (2) a decoupled full-duplex serving stack pairing 16-concurrency L4 listening (`ProsodySSM`, streaming diarization, streaming ASR, and causal speech presence) with 24-slot FP8 H100 full-duplex speaking (`SemPlex`); and (3) a deterministic Rust effect-driven dynamic semantic stateboard (`prosody-semantics` / `prosody-gameboard`) coupled to a bounded **Reasoner RLVR** policy (`Qwen/Qwen3.6-35B-A3B` LoRA trained with CISPO and batch-normalized GDPO directly against the formal Rust verifier).

Because every speaker state is the exact accumulation of write-gated increments ($h_c = h_a + \sum_{a<j\le c}\delta_j$), the append-only increment log is the object of record and any historical state reproduces without approximation error (verified to exact `0.0` distance across 100 speakers through the persistence boundary). On cleaned **VoxCeleb1-O/E/H**, ProsodySSM reaches **1.64% / 1.72% / 2.80% EER** (`minDCF(0.01) = 0.173 / 0.188 / 0.286`, `TAR@1% FAR = 97.5% / 97.5% / 94.1%`) under strictly causal zero-lookahead 80 ms streaming (`future_leak_max_diff = 0.0`, `0.351×` real-time factor, `0.0 MB` VRAM growth over 10 minutes), while its standalone Stage-1 encoder reaches **1.67% Vox1-O EER** at `0.260×` RTF. On longitudinal **SMIIP-TV + LoCoMo-ID** voice drift (391,476 trials, 68 speakers, 23,096 sessions), persistent recurrent state holds flat at **1.83% EER** (`1.71%` rejection @ 2% FAR across 31–90d+), delivering a **93.1% relative reduction in drift rejection** over fixed enrollment (`8.13%` EER / `23.91%` rejection) and substantially outperforming static offline embeddings (`ReDimNet2-B6` and `ECAPA-TDNN`). Across 41 multi-party meetings (VoxConverse and far-field NOTSOFAR-1, 5,000 segments, 265 speakers), write-gated attribution achieves **0.941 B³-Precision** and **0.851 link precision**. Finally, on 32 held-out enterprise semantic reasoning tasks graded by the deterministic Rust `Gameboard` Judge, **Reasoner RLVR** lifts admission from **0.0% (0/32, reward 0.0016)** on base `Qwen/Qwen3.6-35B-A3B` to **84.4% (27/32, reward 0.6715)** at step 50 and **0.6974** mean reward at step 99 (**100.0%** admission on both tool-gating and unanswerable abstention).

---

## 1. Introduction and the Persistence Problem

### 1.1 What a transcript cannot carry

Full-duplex speech-to-speech models remain stateless across sessions: they retain neither who spoke last week nor how that caller sounds relative to their own acoustic baseline. Text memory cannot close this gap. Transcription preserves lexical content while discarding vocal-tract identity, pitch range, vocal effort, speaking rate, and speaker-relative deviation. An agent that remembers only text cannot know that a returning caller is quieter and flatter today than across their previous three calls, nor can it separate two speakers in a shared room without relying on fragile recording-local cluster indices.

Closing this gap requires promoting the speaker from a transient diarization label to a **persisted dynamical object**. Once each person owns a fixed-dimensional recurrent state that evolves strictly on the audio clock, every useful acoustic quantity—identity continuity, speaker-relative presence, and memory salience—becomes a readout of one trajectory.

### 1.2 The two-call persistence topology

The minimal operational scenario that requires persistent acoustic state is two consecutive conversations. Call A contains speakers $S$ and $X$; Call B, recorded later under a different channel or interlocutor, contains speakers $S$ and $Z$. At the close of Call A, the system persists evolved speaker states for $S$ and $X$. During Call B, retrieval preloads candidate historical lineages: speech from $S$ must continue $S$'s persisted trajectory, speech from $Z$ must mint a new speaker, and no span from $Z$ may ever mutate $S$'s state. Every identity protocol in Section 5—single-utterance verification, multi-month longitudinal drift, cross-meeting attribution, and the live two-call gate—grades this topology under scale and acoustic shift.

### 1.3 Attribution as an authorization problem

Persistence turns speaker attribution from a clustering metric into a safety boundary:

1. **Routing is safety-critical.** If speech from speaker $B$ advances speaker $A$'s persisted state, $A$'s acoustic baseline is poisoned in a way subsequent turns cannot undo without rollback. Authorizing a span to advance durable history is therefore a distinct decision from routing provisional transcripts.
2. **Who-spoke-when is a byproduct.** The diarization timeline is the timestamped readout of authorized state writes. Under uncertainty, abstention (holding a span without advancing any lineage) converts acoustic ambiguity into recoverable latency rather than irreversible identity corruption.

### 1.4 Canonical vocabulary

- **Frame.** One clock tick of the live acoustic stream: 10 ms (100 Hz) raw log-mel spectrogram frames downsampled causally to 40 ms (25 Hz) in the identity/clone path, synchronized to the 80 ms (12.5 Hz) serving grid shared with Mimi, streaming Sortformer, streaming ASR, and SemPlex.
- **Step.** One causal state transition advancing a speaker lane by one frame or grid chunk.
- **Lane.** One speaker's trajectory inside a conversation: a fixed-size recurrent state, its additive Bayesian clone sufficient statistics, and the append-only log of accepted spans. A resolved lane is that person's **lineage**.
- **Speaker state.** The persisted recurrent tensors and saturated Bayesian sufficient statistics keyed to a canonical `person_id` UUID.
- **Clone.** The heteroscedastic generative acoustic decoder conditioned on a speaker state, evaluating how well that state explains observed 80-bin mel frames relative to a speaker-agnostic null model.
- **State write & write gate.** Folding an accepted span into durable speaker history, governed by a conservative policy strictly separated from provisional routing.
- **Hold & Commit.** A hold advances no speaker lineage while recurrence continues on the audio clock; a commit publishes a discrete attribution event on the product wire (which carries zero raw confidence, similarity, or probability scalars).

### 1.5 Three thesis claims

We separate three claims that differ in formal status and falsification criteria:

- **Claim 1 (Trajectory and Fold Claim).** *For any continuous speech span $A = (x_{t_0}, \dots, x_{t_n})$, attribution resolves exhaustively to extension of a unique known speaker's lineage, certified birth of a new speaker, or a hold that mutates nothing. Along every lane, the state satisfies the exact fold identity $h_c = h_a + \sum_{a < j \le c} \delta_j$, making the append-only increment log the lossless object of record.*
- **Claim 2 (Causal Generative Bayesian Identity Claim).** *A strictly causal $O(1)$-state 2D-to-1D Mamba encoder decoupled from a 25 Hz quadratic generative clone and scored via Silnova-saturated Two-Covariance Bayesian LLR achieves sub-2% EER on cleaned VoxCeleb1-O/E with zero future lookahead, constant VRAM over long streams, and over 90% relative reduction in longitudinal voice-drift rejection compared to static enrollment.*
- **Claim 3 (Decoupled Full-Duplex Serving and Formally Verified Reasoning Claim).** *Persistent speaker state integrates end-to-end into a multitenant full-duplex voice agent (`ProsodySSM` + `SemPlex`) where dialogue commitments, referent anchoring, policy arbitration, and tool execution are governed by a deterministic effect-driven Rust semantic kernel (`prosody-semantics` / `prosody-gameboard`), and an open-world LLM proposer trained with Reasoner RLVR directly against that formal verifier learns reliable schema-valid, tool-gated semantic resolution without delegating authority to the LLM.*

---

## 2. The Speaker as a Recurrent Trajectory

> **Governing principle.** *Identity is the invariant lineage of a speaker-conditioned dynamical system; memory is the timestamped sequence of accepted state revisions along that lineage.*

### 2.1 One recurrence, four readouts

Let speaker $i$ carry a fixed-dimensional state $h_i(t) \in \mathbb{R}^d$ evolving causally from a shared zero origin:

$$
h_i(t) = f\big(h_i(t - 1),\, x_t\big), \qquad h_i(0) = 0
$$

Because every lane opens at the same immutable origin $h_0 = 0$, identity lives entirely in the audio folded into the trajectory rather than in initialization. Writing $h_t$ for the active lane, one recurrence yields four first-class readouts:

$$
\begin{aligned}
h_0 &\qquad \text{origin record: immutable zero anchor} \\
h_t &\qquad \text{accumulated trajectory state (fixed dimension } d\text{)} \\
s_t = h_t - h_0 &\qquad \text{presence: speaker-relative acoustic state} \\
\delta_t = h_t - h_{t-1} &\qquad \text{increment: identity-conditioned innovation}
\end{aligned}
$$

The system runs on exactly two clocks: the continuous audio **step clock** (40 ms / 80 ms frames) driving recurrence and full-duplex speech generation, and the model-committed **commit clock** where discrete attributions, semantic state transitions, and memory events land. Speech presence is a continuous acoustic readout alongside recurrence; no downstream VAD gate, silence heuristic, or transcript boundary may pause or reorder the recurrent state.

### 2.2 The fold identity

Defining $\delta_j = h_j - h_{j-1}$, induction yields the accumulated and interval forms:

$$
\begin{aligned}
h_n &= h_0 + \sum_{j \le n} \delta_j, \\
h_c &= h_a + \sum_{a < j \le c} \delta_j \qquad \text{for every interval } a < c \text{ along a lane.}
\end{aligned}
$$

The sum telescopes identically, establishing an exact bijection between state sequences and increment logs with four operational consequences:

1. **Exact replay.** Any historical state $h_k$ reproduces via one prefix sum with zero approximation error.
2. **Linear curability.** A false assimilation $\delta_j$ shifts subsequent states linearly; rollback to the last trusted state truncates the log at $j - 1$.
3. **Bounded live state, unbounded archive.** Live serving state stays fixed in $\mathbb{R}^d$ across minute one and minute ninety while durable history grows strictly in external storage.
4. **Derived checkpoints.** Periodic snapshots cache partial sums to bound replay latency without usurping the increment log as the object of record.

### 2.3 Exhaustive three-fate trichotomy and evolving tip comparator

For any continuous speech span $A$, exactly one outcome holds: (1) **Extension**, where a unique known lineage accepts $A$ and appends its increments; (2) **Birth**, where zero existing lineages accept $A$ and a held provisional run passes self-consistency certification (its prefix state explains its continuation better than the null model); or (3) **Hold**, where ambiguity or insufficient evidence defers the span without mutating any persisted state. Under pairwise-disjoint reachable supports, uniqueness in Case 1 is a conditional theorem (Appendix B); the collision rate measured in Section 5 quantifies proximity to this precondition.

Crucially, verification judges incoming speech against the **current consolidated lineage tip $h^*$** rather than a frozen enrollment vector captured during a speaker's first seconds. Aging, microphone changes, vocal fatigue, and room acoustics move a speaker's realization over months; pulling returning speech back toward a frozen first-call template destroys long-term recall, whereas updating the tip behind a conservative write gate tracks genuine longitudinal drift without increasing false assimilation (verified empirically on SMIIP-TV in Section 5.3).

---

## 3. Strictly Causal $O(1)$ Architecture and Two-Covariance Bayesian LLR

### 3.1 Breaking the neural codec verification ceiling: `CausalReDimMamba`

Prior neural codec studies demonstrate that low-bitrate neural audio quantization imposes an acoustic ceiling on speaker verification (Thakur et al., 2025, [arXiv:2509.02771](https://arxiv.org/abs/2509.02771)). Our own ablations confirm this: on frozen 12.5 Hz Mimi pre-quantization latents, a 14.5M-parameter 6-layer Mamba trunk with an $O(1)$ streaming frame head distilled from TitaNet-L plateaued at **7.69% VoxCeleb1-O EER** (`6.58%` specialist-enrolled, `12.00%` on 2 s probes), because 12.5 Hz codec compression discards fine F3/F4 vocal-tract formant harmonics required to separate hard impostors.

To eliminate this ceiling while preserving strictly causal $O(1)$ streaming memory, ProsodySSM separates **acoustic-prosodic trajectory modeling** (80 ms Mimi trunk for speech presence, entity spans, and prosodic contours) from **raw-acoustic speaker-state encoding and generative verification** (`CausalReDimMamba` + `ProsodyGenerativeClone`).

`CausalReDimMamba` (`16.06M` parameters in our evaluated v2 configuration) processes 16 kHz audio through 80-bin log-mel spectrograms (`n_fft=512`, 25 ms window, 10 ms / 100 Hz hop, `20–7600 Hz`, pre-emphasis `0.97`) normalized with strictly causal running EMA cepstral mean normalization (`cmvn_ema_decay = 0.995`). Its backbone preserves explicit 2D frequency-time structure across four residual stages—eliminating the early temporal collapse of flat 1D stems:

- **Constant-volume 2D-to-1D causal highway:** Four stages with frequency resolutions `F = 80 → 40 → 20 → 10`, channel widths `C = 32 → 64 → 128 → 256` (maintaining constant `C · F = 2560` across all stages), stage depths `(3, 4, 5, 3)` 2D residual blocks, and causal temporal strides `(1, 2, 2, 1)`—preserving 100 Hz resolution in Stage 1 and 50 Hz in Stage 2 before reaching 25 Hz (40 ms) in Stages 3–4. Every 2D convolution is bidirectional along frequency (all 80 bins arrive simultaneously at frame $t$) and strictly left-padded along time, paired with causal EMA frequency-wise squeeze-excitation (`fwSE`) and zero-leakage frame-local normalization.
- **Interleaved causal 1D Mamba-3 + Frame-level Dense MoE:** Inside each stage, the 2560-d highway projects into compact 1D temporal mixers (`d_1d = 128`, `headdim = 32`, `d_state = 64` in evaluated v2; configurable to `d_1d = 256`) pairing a strictly causal ring-buffered depthwise `Conv1d` (`k = 7`), a **Mamba-3 SISO** block (Lahoti et al., 2026, [arXiv:2603.15569](https://arxiv.org/abs/2603.15569)) with exact current-step exponential-trapezoidal discretization ($h_t = \alpha_t h_{t-1} + \beta_t u_{t-1} + \gamma_t u_t$, $\beta_t = \alpha_t (1 - \lambda_t)\Delta_t$, $\gamma_t = \lambda_t \Delta_t$) and complex-valued RoPE state transitions for oscillatory formant tracking, and a 4-expert strictly per-frame causal **Frame-level Dense MoE** FFN (adapting MECT, Zheng et al., 2026, [arXiv:2609.24061](https://arxiv.org/abs/2609.24061)). Chunked-SSD execution (`chunk_size = 64`) matches recurrent `step()` bit-for-bit to float32 rounding.
- **Zero-lookahead multi-scale fusion and exact $O(1)$ online pooling:** All four stage outputs align to 25 Hz via causal left-padded box-average decimation and channel-wise softmax fusion, feeding exact $O(1)$ online log-sum-exp attentive statistics pooling (`OnlineLogSumExpSums`: `(max_logit, denom, first, second, prec_sum)`), which is algebraically identical to full-utterance attentive statistics pooling with zero $O(T)$ cache growth.

**Decoupled two-stage training.** Joint optimization of discriminative speaker margins and acoustic mel reconstruction suffers from severe gradient-direction and variance conflict (collapsing intra-speaker variance needed for verification vs. retaining frame-level acoustics needed for reconstruction). We therefore strictly decouple training:

- **Stage 1A/1B (Causal Encoder):** Trains `CausalReDimMamba` with AdamW, **SphereFace2-C** binary hyperspherical classification (`s = 32, t = 3, λ = 0.7`, stationary bias initialization `b_0`; Wen et al., 2021, [arXiv:2108.01513](https://arxiv.org/abs/2108.01513)), MUSAN/RIR augmentation, and **single-pass causal DAME-FT-HW** (adapting Jung et al., 2026, [arXiv:2601.13999](https://arxiv.org/abs/2601.13999)), where causal Mamba harvests exact `1.0 s`, `2.0 s`, and `6.0 s` prefix states in a single 6 s forward pass (`m ∈ {0.0, 0.15, 0.30}`), finalized with FP32 SWA and distributed `SyncBatchNorm` recalibration. Our active SOTA scaling track further adds clean-audio offline-to-causal distillation from frozen `ReDimNet2-B6` (`vb2+vox2+cnc2_v0`) plus multi-corpus expansion (`VoxPopuli` + cross-session speech).
- **Stage 2A (Frozen-Encoder Generative Clone):** Freezes Stage 1 completely (guaranteeing zero verification degradation) and trains `CausalAcousticCloneDecoder` to reconstruct cross-session mel frames from the frozen speaker state $\phi_s$.

### 3.2 Heteroscedastic quadratic generative voice clone: `ProsodyGenerativeClone`

Rather than scoring speakers by cosine distance over discriminative embeddings, `ProsodyGenerativeClone` (`12.19M` decoder in evaluated v2; `7.97M` in the updated TVTSyn + residual adapter revision) evaluates *whose generative voice model better explains the observed 25 Hz (40 ms) raw 80-bin mel spectrogram $m_t$* relative to a speaker-agnostic null model $\phi = 0$.

1. **Speaker-erased causal phonetic bottleneck:** Each 25 Hz frame passes through fast 0.4 s causal per-bin temporal EMA vocal-tract erasure (`content_ema_decay = 0.90`), causal delta-mel features, and a **Finite Scalar Quantization** bottleneck (`FSQ(5, 5, 5, 5)` = 625 discrete phonetic states, ~9.3 bits / 40 ms; Mentzer et al., 2024) regularized by a Gradient Reversal Layer (GRL) speaker adversary and optional CleanCodec SSL phonetic distillation (Kwek et al., 2026, [arXiv:2606.04418](https://arxiv.org/abs/2606.04418)).
2. **Lagged loudness-only prosody:** Per-frame loudness energy is lagged by one frame (`causal_shift_prosody = True`) and spectral centroid/slope/tilt are explicitly excluded so the null head cannot absorb microphone gain or F3/F4 vocal-tract timbre.
3. **Linear-in-state quadratic acoustic conditional:** Given causal phonetic state $c_{\le t}$ and lagged loudness $p_{<t}$, a 3-layer causal Mamba-3 decoder (`d_decoder = 384`, basis rank `K = 48`) predicts the null mean $\mu_{\mathrm{null},t}$, heteroscedastic formant precision $\Lambda_t = \mathrm{diag}(\exp(-\mathrm{logvar}_{\mathrm{null},t}))$ (clamped to `[-4.0, 2.0]` to up-weight voiced harmonic formants over unvoiced fricative noise), and frame-level vocal-tract basis $F_t B_t$. In our updated decoder, $B_t$ is assembled causally by content-synchronous attention over 48 low-rank universal timbre facets (`GlobalTimbreMemory`, adapting TVTSyn; Quamer et al., 2026, [arXiv:2602.09389](https://arxiv.org/abs/2602.09389)) while remaining **strictly linear in $\phi_s$**:

$$
\begin{aligned}
\mu_t(\phi_s) &= \mu_{\mathrm{null},t} + F_t (B_t \phi_s), \\
\mathrm{LLR}(A \mid \phi_s) &= \sum_{t \in A} \big[\mathrm{NLL}_t(0) - \mathrm{NLL}_t(\phi_s)\big] = G_A^\top \phi_s - \tfrac{1}{2}\,\phi_s^\top H_A \phi_s
\end{aligned}
$$

where the precision-weighted acoustic score vector and positive-semidefinite Fisher information matrix are exact additive sums over frames:

$$
G_A = \sum_{t \in A} B_t^\top F_t^\top \Lambda_t (m_t - \mu_{\mathrm{null},t}) \in \mathbb{R}^R,
\qquad
H_A = \sum_{t \in A} B_t^\top (F_t^\top \Lambda_t F_t) B_t \in \mathbb{R}^{R \times R}
$$

Because $(G_A, H_A, \mathrm{null\_nll}_A, n_A)$ accumulates additively in float32 frame by frame (`CloneEvidence`), streaming execution maintains **strict $O(1)$ memory** with exact mathematical equivalence to full-span Gaussian log-likelihood evaluation.

### 3.3 Closed-form Two-Covariance Bayesian LLR, precision saturation, and overflow-proof serialization

Evaluating raw frame-summed likelihoods across multi-second turns and multiple sessions runs into a classical statistical pitfall: consecutive speech frames are strongly correlated over 200–500 ms and share session channel effects, causing raw Fisher precision $H_u$ to over-count effective observations and letting one long noisy session drown out prior calls ([Kenny et al., 2013](https://doi.org/10.1109/ICASSP.2013.6639151); Silnova et al., 2020, [arXiv:2004.04096](https://arxiv.org/abs/2004.04096)).

ProsodySSM resolves this in closed form via **Two-Covariance Bayesian marginal log-evidence**:

1. **Silnova Eq. 11 within-session precision saturation.** Before folding utterance or session $u$ across calls, its correlation-scaled evidence $(\tau G_u, \tau H_u)$ is saturated by within-session channel precision $W = w I$ (default `within_prec = 512.0` in production):

$$
\tilde{H}_u = W - W (W + \tau H_u)^{-1} W = \big(W^{-1} + (\tau H_u)^{-1}\big)^{-1} \preceq W,
\qquad
\tilde{G}_u = W (W + \tau H_u)^{-1} (\tau G_u)
$$

Every single session's precision is bounded by $W$, while $K$ independent sessions sum linearly ($\hat{G}_s^{(K)} = \gamma \hat{G}_s^{(K-1)} + \tilde{G}_{s,K}$, $\hat{H}_s^{(K)} = \gamma \hat{H}_s^{(K-1)} + \tilde{H}_{s,K}$, with multi-month decay $\gamma \in [0.97, 1.0]$), shrinking posterior speaker variance monotonically as $O(1/K)$ (Sholokhov et al., 2023, [arXiv:2302.09523](https://arxiv.org/abs/2302.09523)).
2. **Closed-form Bayesian LLR.** Integrating out latent speaker state $\phi \sim \mathcal{N}(0, P_0^{-1})$ under the variance-matched hyperspherical prior $P_0 = R I$ ($R = 256$), with optional fusion of the causal Mamba state observation $(w_{\mathrm{enc}}\phi_u, w_{\mathrm{enc}}I)$, yields exact float64 Cholesky marginal log-evidence with PSD eigendecomposition repair:

$$
\begin{aligned}
E(G, H) &= \frac{1}{2}\left[ G^\top (P_0 + H)^{-1} G - \log\frac{|P_0 + H|}{|P_0|} \right], \\
\mathrm{LLR}_{\mathrm{Bayes}}(A, B) &= E(\tilde{G}_A + \tilde{G}_B,\, \tilde{H}_A + \tilde{H}_B) - E(\tilde{G}_A, \tilde{H}_A) - E(\tilde{G}_B, \tilde{H}_B)
\end{aligned}
$$

Verified directly on real recorded human speech in production tracking (`ContinuousSpeakerTracking`, replacing TitaNet cosine matching), Two-Covariance Bayesian LLR produces **`+60.52 nats`** on same-speaker turns versus **`−50.10 nats`** and **`−37.98 nats`** on different-speaker turns.

3. **Overflow-proof diagonal-scaled Fisher serialization.** Persisting $256 \times 256$ Fisher matrices across calls in naive float16 overflows above `65,504` on long sessions and breaks positive semidefiniteness. Following [Higham, Pranesh, and Zounon (2019)](https://doi.org/10.1137/18M1229511), `CloneTurnEvidence` factors $H = D C D$ where $D = \mathrm{diag}(\sqrt{\max(\mathrm{diag}(H), 0)})$ stores in float32 (`h_diag_f32`, 1 KB) and the symmetrized unit-diagonal correlation matrix $C \in [-1, 1]^{R \times R}$ stores in float16 (`h_corr_f16`, 128 KB), eliminating overflow while preserving conditioning across the persistence boundary.

4. **Why cosine similarity is excluded as a decision rule.** Cosine over learned trajectory vectors is retained strictly as an offline diagnostic for comparability against discriminative leaderboards. On cross-session identification pools, impostor best-match cosine reached a median of `0.976` (causing fixed thresholds to admit everyone, FAR `1.0`), whereas Two-Covariance Bayesian LLR explicitly accounts for duration, formant precision, and channel saturation in calibrated nats.

### 3.4 Atomic arbiter, conservative write gate, and sequential recognition

For every offered span, each open lane evaluates its own Bayesian LLR independently with no cross-lane argmax or nearest-match fallback. The atomic arbiter maps per-lane verdicts to one discrete outcome:

- **Exactly one lane accepts:** commit the span and authorize the state write into that lineage.
- **Zero lanes accept:** hold provisionally and mint a new lineage only upon passing `GenerativeBirthCertificate` self-explanation.
- **Two or more lanes accept:** flag a clone-uniqueness collision, hold the span, and mutate zero lineages.

The settled target decision rule is correlation-calibrated **Wald's SPRT** (Wald, 1947; Wald & Wolfowitz, 1948; Appendix A), where upper and lower bars derive directly from the product's wrong-write budget $\alpha$ scaled across $N$ active lanes ($\log((1-\beta)N/\alpha)$). Abstention converts classifier imperfection into bounded latency; committed history is strictly append-only with no lane merges or reassignments.

---

## 4. Decoupled Full-Duplex Serving, Formal Dynamic Semantics, and Reasoner RLVR

### 4.1 Decoupled listening (`ProsodySSM`) and full-duplex speaking (`SemPlex`)

Early prototypes colocated PersonaPlex inside the listening container. We retired that topology on 2026-10-25 in favor of strict service decoupling bridged fail-open by the API gateway (`WS /v1/realtime`):

- **Listening service (`ProsodySSM`, 1× NVIDIA L4, `predict_concurrency = 16`):** Runs frozen Mimi (12.5 Hz), the 14.5M ProsodySSM acoustic-state trunk (`ProsodySpeechPresence` `0.9856` AUC, entity spans, prosody contours), `GenerativeCloneSpeaker` (`CausalReDimMamba` + `ProsodyGenerativeClone`, 80 ms `step_batched` and GPU `extract_evidence_batch`), streaming Sortformer (span bounding), and streaming Nemotron ASR on one 80 ms frame clock. A 32-slot `MicroBatchScheduler` and Rust `prosody_duplex` Opus frame pump batch up to 16 concurrent calls per L4 replica under distributed Valkey/Redis seat leases (`SeatPool`) with immutable `(tenant, session_id)` socket binding, per-connection state isolation, and path-guarded tenant storage.
- **Speaking service (`SemPlex`, 1× NVIDIA H100, `predict_concurrency = 24`):** Runs a batched 80 ms `SequenceBatcher` over `nvidia/personaplex-7b-v1` (Roy et al., 2026, [arXiv:2602.06053](https://arxiv.org/abs/2602.06053)) with an FP8 quantized backbone, FP8 pinned-prefix RoPE KV ring (`PinnedRing`, halving per-row context memory from `0.8 GB` to `0.4 GB`), CUDA-graphed `BatchedMimiCodec`, an 8-step `AgentDepformer` (generating only the agent's 8 codebooks rather than echoing caller tokens), and colocated 80 ms / 160 ms Nemotron ASR—measured on H100 at **28.0 ms p50 / 29.0–29.8 ms p99** step latency across $N = 1\text{--}8$ concurrent calls inside `29.8 GiB` VRAM for 24 slots. For mid-utterance knowledge grounding without halting full-duplex speech, SemPlex trains a temporal-only `r = 64` LoRA (`Intent.Know`, silent control delimiters `{1, 2}`, max 32 tokens) using **HiPLEX** control/content factorization, **NVlabs GDPO** global batch-wise multi-reward normalization (Liu et al., 2026, [arXiv:2601.05242](https://arxiv.org/abs/2601.05242)), **CISPO** clipped importance ratios (MiniMax, 2025, [arXiv:2506.13585](https://arxiv.org/abs/2506.13585)), and **CHORD-$\phi$** reference SFT regularization (Zhang et al., 2025, [arXiv:2508.11408](https://arxiv.org/abs/2508.11408)).

Crucially, ProsodySSM owns speaker identity, turn boundaries, and speaker-relative measurement; the speaking loop is told who is speaking and never decides identity.

### 4.2 State-splicing runtime and delta-indexed episodic memory

Asynchronous voice calls create divergent histories that force Transformer serving stacks to manage variable-length KV caches. Because every ProsodySSM lane carries a fixed-shape recurrent state (`~1.6 MB` in bf16 for the 6-layer Mimi trunk plus constant-size `CloneTurnEvidence`), the scheduler **gathers** active lane states into dense matrices, executes **one shared recurrent step** alongside colocated ASR encoder/decoder caches (analogous to cellular batching; [Gao et al., 2018](https://doi.org/10.1145/3190508.3190541)), and **scatters** updated rows back to their owners. Live memory scales strictly as $O(B d)$ and per-tick compute as $O(B \cdot C_F(d))$, completely independent of elapsed conversation duration $T$.

Every persisted speaker state carries a checkpoint fingerprint; version mismatches refuse to resume rather than folding incompatible trajectories. Decisive excursions of $\delta_t$ against a committed speaker's own Mahalanobis transition covariance emit timestamped episodic memory events bound at scheduler emission time to their aligned words:

$$
m_{s,k} = (s,\, t_k,\, \delta_k,\, y_k,\, \rho_k)
$$

Retrieval runs two independent routes—recency-discounted acoustic salience over $\delta_k$ and semantic similarity over $y_k$—returning replayable moments rather than lossy summaries.

### 4.3 Effect-driven dynamic semantics and deterministic stateboard (`prosody-semantics` / `prosody-gameboard`)

Voice agents that let an unconstrained LLM decide tool calls, policy compliance, and entity bindings suffer from hallucinated arguments, skipped regulatory readbacks, and cross-speaker confusion. ProsodyAI separates **open-world semantic proposal** from **formal verification and execution authority** using a native Rust semantic kernel compiled into both the speaking runtime (PyO3) and the multi-tenant agent server (N-API):

- **Effect-driven compositional semantics:** Implements Bumford and Charlow (2025, [arXiv:2504.00316](https://arxiv.org/abs/2504.00316)) primitive effect functors (`R_o`, `W_o`, `S`, `C_r`), type-driven mode search, writer–reader adjunction cancellation (`W_o ⊣ R_o` counit $\varepsilon$), and continuation lowering, paired with finite-domain modal-SAT entailment and Groenendijk–Stokhof answerhood.
- **UUID-labeled open scoped rows and quotation isolation:** Implements open scoped rows (Toohey et al., POPL 2026, [doi:10.1145/3776662](https://doi.org/10.1145/3776662)) with Kaplan two-dimensional character isolation so reported speech never leaks quoted referents into the caller's outer commitments.
- **Persistent Merkle-UUIDv5 `UuidHamt` stateboard:** Stores call state, commitments, discourse issues, tasks, and observations in a persistent 32-way bitmap hash-array mapped trie with $O(1)$ snapshots, $O(\Delta)$ structural diffs, 128-bit Merkle state roots, and bi-temporal `as_of(event_ms, know_ms)` replay.
- **Monotone 4-stage referent anchoring to `person_id`:** Strictly separates witnessed spoken phrases (`Observed`) from call-scoped slots (`LocallyResolved`), account candidate sets (`EnclosingResolved`), and verified world individuals (`IdentityAnchored`). ProsodySSM's verified `person_id` supplies the native acoustic Rung-4 anchor for speakers, while whole-assignment constraint narrowing discharges entity slots via `W_o ⊣ R_o` counit—failing closed under ambiguity.
- **Non-transitive defeasible deontic policy and past-time LTL monitors:** Evaluates conflicting tenant directives (`[O]/[F]/[P]`, `strict > defeasible`, superiority relations) to a discrete, confidence-free grounded fixpoint (`Proved`, `Open`, `Defeated`, `Contradicted`) and enforces compiled past-time LTL `Before` monitors (`Once`, `Historically`, `Yesterday`, `Since`—e.g., verifying that a spoken readback was affirmed by the verified speaker) before releasing any tool call or PII redaction plan.

### 4.4 Reasoner RLVR over the deterministic Rust Gameboard oracle

When the deterministic semantic graph cannot entail an answer from existing typed commitments—or must lift untyped JSON returned by an external CRM, billing, or clinical API into typed `SemTerm` propositions—the Director invokes a bounded **Reasoning Model** (`Action::Resolve` / `Action::Judge`). Rather than relying on prompt engineering or unconstrained LLM tool use, we train the Reasoner via **Reinforcement Learning with Verifiable Rewards (RLVR)** using the compiled `prosody-gameboard` Rust binary as a sub-millisecond deterministic oracle:

- **Policy and optimization:** `Qwen/Qwen3.6-35B-A3B` with rank-32 LoRA (`r = 32`, `lr = 1.5e-5`, `group_size = 8`, `tasks_per_step = 4`, `temperature = 1.0`, `max_tokens = 768`), preceded by a 2-step SFT warmup over golden typed `Term` AST examples, then trained with **CISPO** clipped importance sampling and **NVlabs GDPO Eq. 6** group-centered, global batch-normalized advantages.
- **Verifiable formal reward:** Every candidate completion is graded deterministically by `prosody-gameboard` (`grade-resolve` and `grade-judge`) across eight formal checks—JSON schema validity, closed-lexicon type checking, formal `Judge` admission, `K_admit` transition admission, answerhood completeness, syntactic parse-back fidelity, goal entailment, and proof-carrying `derive_tools() == Ready` unlock—blended with a 0.15-weight naturalness term strictly gated on formal admission. Hallucinated predicates or unsupported claims score near zero.
- **Task suite:** Balanced across five enterprise verticals (order status, billing, appointments, account changes, cancellation) plus multi-agent healthcare, legal, and customer-support topologies spanning `resolve_entailed`, `resolve_raw_evidence`, `resolve_unanswerable`, `resolve_tool_gate`, and `judge_raw_evidence`.

---

## 5. Empirical Evaluation

Every ProsodyAI metric below comes directly from completed, immutable evaluation artifacts. In-flight training curves are never reported as evaluation results.

### 5.1 Evidence tiers

| Statement | Tier | Verification Basis |
| --- | --- | --- |
| Fold identity, exact replay, linear curability | Proved by construction; measured | Telescoping sum (§2.2); verified to exact `0.0` distance across 100 speakers and 4 state views through bytes serialization (§5.4) |
| Strict zero-lookahead causality & $O(1)$ streaming parity | Measured | `future_leak_max_diff = 0.0`, `phi_diff_20ms = 5.38e-5`, `g_diff_40ms = 7.63e-5`, `0.0 MB` VRAM growth over 10 min (§5.4) |
| Sub-2% causal $O(1)$ speaker verification via Two-Covariance Bayesian LLR | Measured | **1.64% / 1.72% / 2.80%** cleaned VoxCeleb1-O/E/H EER; **1.67%** standalone Stage-1 encoder (§5.2) |
| Longitudinal persistence beats static enrollment under multi-month drift | Measured | **1.83%** persistent vs. **8.13%** fixed ablation EER on 391,476 SMIIP-TV + LoCoMo-ID trials (**93.1%** relative rejection reduction) (§5.3) |
| High-precision write-gated cross-meeting attribution | Measured | **0.941 B³-Precision** (`0.923` VoxConverse, `0.959` NOTSOFAR-1), **0.851** link precision across 41 meetings / 5,000 segments (§5.5) |
| Reasoner RLVR unlocks formal semantic admission & tool gating | Measured | Paired 32-task held-out eval: **0.0% → 84.4%** admitted, **0.0016 → 0.6974** reward, **100%** tool-gate & unanswerable accuracy (§5.6) |
| Decoupled real-time multitenant serving (L4 listening + H100 speaking) | Measured | `0.260×` / `0.351×` clone RTF; SemPlex `28.0 ms` p50 H100 pass (`24` FP8 slots); `0.9856` AUC speech presence (§4.1, §5.5) |
| Pure decoder-only (`w_enc = 0`) sub-2% verification & multi-corpus scaling | Active / open | TVTSyn + residual adapter + `ReDimNet2-B6` KD + multi-corpus training active; graded upon completion (§7.2) |
| Paired SemPlex `Full-Duplex-Bench v1/v1.5` & `SimIF-Bench` deltas | Active / open | Paired `on` vs. `off` cloud evaluation running; zero speculative numbers reported (§5.7) |
| Acoustic innovation $\delta_t$ beats transcript-only memory retrieval | Open hypothesis | Protocol specified in §5.7; requires human-annotated longitudinal retrieval study |

### 5.2 Speaker verification on cleaned VoxCeleb1-O/E/H

We evaluate zero-shot speaker verification on the three standard cleaned VoxCeleb1 protocols—**Vox1-O** (`veri_test2.txt`, 37,611 trials), **Vox1-E** (`list_test_all2.txt`, 579,818 trials), and **Vox1-H** (`list_test_hard2.txt`, 550,894 trials)—with zero speaker overlap against our VoxCeleb2-dev training set (5,994 speakers). Table 1 positions ProsodySSM against primary-source 2020–2026 baselines retrieved in our December 2026 literature audit.

| Model | Regime & State | Params | Train Data | Vox1-O EER (%) | Vox1-E EER (%) | Vox1-H EER (%) | Streaming RTF |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| **w2v-BERT 2.0 + LoRA-MFA** ([Li et al., 2025](https://arxiv.org/abs/2510.04213)) | Offline SSL PTM | 586M | VB2 + VC2 | 0.15 | — | — | Offline |
| **MECT-B2\*** ([Zheng et al., 2026](https://arxiv.org/abs/2609.24061)) | Offline (+AS-Norm+QMF) | 9.6M | VB2 + VC2 | 0.22 | 0.28 | 0.52 | Offline |
| **MECT-B2** ([Zheng et al., 2026](https://arxiv.org/abs/2609.24061)) | Offline | 9.6M | VC2 | 0.27 | 0.46 | 0.85 | Offline |
| **C2D-ST** ([Ham & Doan, 2026](https://doi.org/10.21437/interspeech.2026-963)) | Offline (+LMFT+QMF) | 6.9M | VC2 | 0.29 | 0.44 | 0.79 | Offline |
| **ReDimNet2-B6** ([Yakovlev & Okhotnikov, 2026](https://arxiv.org/abs/2603.11841)) | Offline (sliding `B6-S` = 4.60×) | 12.3M | VC2 | 0.29 | 0.52 | 0.99 | 4.60× (`B6-S`) |
| **TitaNet-L** ([Koluguri et al., 2022](https://arxiv.org/abs/2110.04410)) | Offline | 25.3M | Multi-corpus | 0.68 | — | — | Offline |
| **ECAPA-TDNN (C=1024)** ([Desplanques et al., 2020](https://arxiv.org/abs/2005.07143)) | Offline | 14.7M | VC2 | 0.87 | 1.12 | 2.12 | Offline |
| **MECT-B2-Causal** ([Zheng et al., 2026](https://arxiv.org/abs/2609.24061)) | Causal 100 ms (growing KV/pool cache) | 9.6M | VC2 | 0.38 | 0.60 | 1.06 | — |
| **FASTDIAR-Large** ([Torgashov & Köpüklü, 2026](https://arxiv.org/abs/2610.02941)) | Causal 80 ms (2 s truncated window) | 10.4M | KD | — | 1.51 | — | 0.17× |
| **ProsodySSM Stage-1 (`CausalReDimMamba`)** *(ours)* | **Strictly causal $O(1)$ 80 ms** | **16.1M** | **VC2** | **1.67** | — | — | **0.260×** |
| **ProsodySSM (`ProsodyGenerativeClone` Bayesian LLR)** *(ours)* | **Strictly causal $O(1)$ 80 ms** | **28.3M** | **VC2** | **1.64** | **1.72** | **2.80** | **0.351×** |

**False-accept operating-point ladder (Two-Covariance Bayesian LLR).** Because production attribution is governed by false-accept budgets rather than equal-error balance, Table 2 reports exact `minDCF` and true-accept rates (TAR) at strict false-accept ceilings across all three cleaned splits:

| Split | Trials | EER (%) | minDCF (0.01) | minDCF (0.001) | TAR @ 0% FAR | TAR @ 0.01% FAR | TAR @ 0.1% FAR | TAR @ 1% FAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **VoxCeleb1-O** | 37,611 | **1.64** | **0.173** | 0.224 | **77.60%** | 81.82% | **88.53%** | **97.52%** |
| **VoxCeleb1-E** | 579,818 | **1.72** | **0.188** | 0.338 | 50.45% | 75.41% | **89.91%** | **97.49%** |
| **VoxCeleb1-H** | 550,894 | **2.80** | **0.286** | 0.472 | 21.58% | 61.28% | **81.09%** | **94.13%** |

**Substrate and architecture progression (why raw 2D-to-1D log-mel + Bayesian LLR matters).** On identical cleaned VoxCeleb1-O trials, moving across our own architecture progression shows where the gain comes from:

- Frozen 12.5 Hz Mimi latents + 14.5M Mamba trunk + TitaNet-distilled $O(1)$ streaming frame head: **7.69%** EER (`minDCF = 0.753`, `6.58%` specialist-enrolled).
- Raw 100→25 Hz log-mel + flat-1D causal Mamba-SE: **6.84%** EER (`minDCF = 0.658`).
- Raw 100→25 Hz log-mel + causal MFA-Conformer: **3.32%** EER (`minDCF = 0.285`).
- Raw 100→25 Hz log-mel + 4-stage 2D-to-1D `CausalReDimMamba` SWA: **1.67%** EER (`minDCF = 0.175`) — a **4.6× error reduction** over the distilled Mimi-latent head.
- Full `ProsodyGenerativeClone` Two-Covariance Bayesian LLR: **1.64%** EER (`minDCF = 0.173`, `TAR@0% FAR = 77.6%`), adding calibrated generative acoustic evidence with zero degradation over Stage 1.

Two honest distinctions remain clear: (1) on isolated single-utterance trials, offline full-utterance models (`ReDimNet2-B6` `0.29%`, `MECT-B2*` `0.22%`, `w2v-BERT 2.0` `0.15%`) and growing-cache causal transformers (`MECT-B2-Causal` `0.38%`) retain a single-clip advantage over our VoxCeleb2-only, zero-teacher-KD v2 checkpoint (`1.64%`), whereas sliding-window `ReDimNet2-B6-S` fails real-time budgets by `4.60×` RTF; and (2) in our evaluated v2 Stage-2A checkpoint (pre-TVTSyn / pre-`_TimbreStateAdapter`), Bayesian LLR fuses the causal Mamba state prior with acoustic Fisher evidence (`w_enc = 512`), whereas ablating `w_enc = 0` on that older decoder degrades to `20.34%` raw Vox1-O EER (`17.03%` AS-Norm), motivating our active TVTSyn + `_TimbreStateAdapter` + `ReDimNet2-B6` KD run (§7.2).

### 5.3 Longitudinal voice-drift stability (SMIIP-TV + LoCoMo-ID)

Single-utterance benchmarks hide the failure mode that breaks persistent voice agents in production: human voices drift over weeks and months across aging, mood, vocal fatigue, and recording environments. We evaluate longitudinal identity retention on **SMIIP-TV + LoCoMo-ID** (`391,476` total trials across `68` speakers and `23,096` sessions spanning `0–7d`, `8–30d`, and `31–90d+`), comparing our persistent recurrent state (`state_decay = 0.985`) against our own fixed-enrollment ablation and published SMIIP-TV static-template baselines from EvoSpeakerMem (Zhang et al., 2026, [arXiv:2610.36713](https://arxiv.org/abs/2610.36713)).

| Model & Memory Regime | 0–7d / 0–1d EER (Rej @ 2% FAR) | 8–30d EER (Rej @ 2% FAR) | 31–90d+ / 60–100d EER (Rej @ 2% FAR) | 1 yr EER (Rej) | Overall EER (Rej @ 2% FAR) | TAR @ 1% FAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **ECAPA-TDNN** (static, [Zhang et al., 2026](https://arxiv.org/abs/2610.36713)) | 9.7% (29.8%) | — | 11.2% (40.7%) | 14.0% (55.6%) | — | — |
| **ReDimNet2-B6** (static, [Zhang et al., 2026](https://arxiv.org/abs/2610.36713)) | — (5.19%) | — | — (12.96%) | — | — | — |
| **ProsodySSM** *(fixed-enrollment ablation)* | 6.64% (18.12%) | 7.46% (21.68%) | 8.56% (25.64%) | — | 8.13% (23.91%) | 65.73% |
| **ProsodySSM** *(persistent recurrent state)* | **1.92% (1.71%)** | **1.72% (1.52%)** | **1.88% (1.78%)** | — | **1.83% (1.71%)** | **97.02%** |

Fixed enrollment deteriorates monotonically across every time horizon (`18.12% → 21.68% → 25.64%` below-$\tau$ rejection; `minDCF = 0.774`), mirroring the same collapse seen on static `ReDimNet2-B6` (`5.19% → 12.96%` rejection) and `ECAPA-TDNN` (`29.8% → 40.7% → 55.6%`). By contrast, advancing ProsodySSM's persistent recurrent lineage tip holds error completely flat across all time gaps (`1.92% → 1.72% → 1.88%` EER; `1.71% → 1.52% → 1.78%` rejection; `minDCF = 0.245`), achieving a **93.05% relative reduction in drift rejection** and lifting `TAR@1% FAR` from **65.73% to 97.02%** (`TAR@0.1% FAR: 32.27% → 84.69%`). This directly validates the §2.3 design ruling that the evolving tip $h^*$ must serve as the comparator.

### 5.4 Strict causality, constant-memory $O(1)$ streaming, and fold exactness

We verify architectural guarantees end to end on continuous real speech (`StreamingCausalityEval` and `StreamingConstantMemoryEval`, streaming 10 continuous minutes = 7,500 × 80 ms frames on a single GPU):

| Verification Check | Measured Value | Pass Criterion / Comparator |
| --- | ---: | --- |
| **Future lookahead leak (`future_leak_max_diff`)** | **0.0** | Exact zero sensitivity to future audio perturbation |
| **Streaming-vs-batch parity (`phi_diff` @ 20 / 40 / 80 ms)** | **5.38e-5 / 5.75e-5 / 7.01e-5** | Exact chunk-invariant recurrence (< `1e-3`) |
| **Clone evidence streaming parity (`g_diff` / `h_diff` @ 40 ms)** | **7.63e-5 / 4.88e-4** | Exact additive `(G, H)` accumulation |
| **Stage-1 encoder 10-min streaming** | **0.260× RTF**, `20.6 / 24.3 ms` p50/p99, **160.7 MB** flat (**0.0 MB growth**) | Real-time (`< 1.0×`), constant $O(1)$ VRAM |
| **Full clone 10-min streaming** | **0.351× RTF**, `27.6 / 35.4 ms` p50/p99, **146.95 MB** flat (**0.0 MB growth**) | **13.1× faster** than sliding `ReDimNet2-B6-S` (`4.60×` RTF) |
| **Persistence-boundary fold exactness (`state_prediction`, 100 spk)** | **0.0** within-speaker error across all 4 state views | Exact bytes round-trip vs. `180.98` across-speaker L2 (p05 `142.83`) |

### 5.5 Cross-meeting attribution, out-of-domain generalization, and auxiliary readouts

**Cross-meeting attribution (`CrossMeetingIdentityEval`).** Evaluating conservative write-gated speaker linking across 41 meetings, 5,000 segments, and 265 speakers without oracle speaker counts:

| Corpus | Meetings | Speakers | Segments | B³-Precision | B³-Recall | B³-F1 | Link Precision | Lanes / Spk | Hold Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **VoxConverse** | 18 | 258 | 2,500 | **0.923** | 0.488 | **0.638** | **0.814** | 1.38 | 0.333 |
| **NOTSOFAR-1 (far-field)** | 23 | 7 | 2,500 | **0.959** | 0.076 | 0.141 | **0.887** | 8.43 | 0.669 |
| **Combined** | **41** | **265** | **5,000** | **0.941** | 0.282 | 0.434 | **0.851** | — | — |

The write gate exhibits the intended safety asymmetry: on VoxConverse it achieves **0.923 B³-Precision** and `1.38` lanes/speaker while holding `33.3%` of ambiguous turns; on challenging far-field meeting arrays (NOTSOFAR-1) it maintains **0.959 B³-Precision** (`0.887` link precision) by abstaining on `66.9%` of noisy segments rather than contaminating lineages. Reducing far-field fragmentation and residual contamination (`0.132` overall) is the primary target of multi-corpus far-field training.

**Out-of-domain cross-genre / cross-lingual stress test (`CN-Celeb1.E`).** Evaluating our English-only VoxCeleb2 checkpoint zero-shot on 3,484,292 Mandarin cross-genre trials (196 enrolled speakers, 17,777 test utterances) yields **25.35% Bayesian LLR EER** (ranging from `8.79%` recitation, `20.0%` advertisement, `20.7%` interview, and `21.3%` drama to `39.6%` singing)—consistent with OpenSVBench's finding (Shangguan et al., 2026, [arXiv:2610.13760](https://arxiv.org/abs/2610.13760)) that VoxCeleb-only models suffer sharply under cross-lingual and genre shift, motivating multi-corpus expansion.

**Auxiliary 80 ms serving readouts (`ProsodySSM` Mimi trunk).** On the live 80 ms listening path, `ProsodySpeechPresence` reaches **0.9856 AUC** (replacing Silero VAD internally), spoken entity dictation achieves **98.8% kind accuracy** (`0.942` frame AUC), and recent end-to-end production LiveKit/SIP simulation deck runs achieve **100% turn completion** and **2/2 scenario pass**.

### 5.6 Reasoner RLVR paired held-out evaluation

We evaluate **Reasoner RLVR** (`Qwen/Qwen3.6-35B-A3B` LoRA `r = 32`, CISPO + NVlabs GDPO Eq. 6) paired identically against the untuned base model on **32 held-out enterprise vertical tasks** (8 tasks per kind across `resolve_entailed`, `resolve_raw_evidence`, `resolve_tool_gate`, and `resolve_unanswerable`), graded strictly by the deterministic Rust `prosody-gameboard` formal Judge and `K_admit` transition oracle (zero LLM-as-judge inflation in the paired report):

| Model / Checkpoint | Overall Reward | Admitted Rate | `resolve_entailed` (Rew / Adm) | `resolve_raw_evidence` (Rew / Adm) | `resolve_tool_gate` (Rew / Adm) | `resolve_unanswerable` (Rew / Adm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Base `Qwen/Qwen3.6-35B-A3B`** | 0.0016 | 0.0% (0/32) | 0.000 / 0.0% | 0.000 / 0.0% | 0.000 / 0.0% | 0.006 / 0.0% |
| **Reasoner RLVR (Step 50)** | 0.6715 | **84.4% (27/32)** | **0.511 / 50.0%** | **0.352 / 87.5%** | 0.823 / **100.0%** | **1.000 / 100.0%** |
| **Reasoner RLVR (Step 75)** | 0.6716 | **84.4% (27/32)** | **0.511 / 50.0%** | **0.352 / 87.5%** | 0.823 / **100.0%** | **1.000 / 100.0%** |
| **Reasoner RLVR (Step 99)** | **0.6974** | 75.0% (24/32) | 0.510 / 50.0% | 0.348 / 50.0% | **0.932 / 100.0%** | **1.000 / 100.0%** |

Base `Qwen/Qwen3.6-35B-A3B` fails 100% of formal semantic admissions (`0/32`, reward `0.0016`) due to AST typing errors, out-of-lexicon predicates, and ungrounded assertions. After 50 steps of verifiable RLVR against the Rust `Gameboard` oracle, formal admission jumps to **84.4% (27/32)** (mean reward `0.6715`; `0.7011` in-loop with System One naturalness), reaching **100.0% (8/8)** admission on both **proof-carrying tool gating** (`resolve_tool_gate`, climbing to `0.9316` reward by step 99) and **safe unanswerable abstention** (`resolve_unanswerable`, `1.0000` reward)—demonstrating that formal semantic kernels turn open-world LLMs into high-precision, zero-hallucination voice-agent proposers.

### 5.7 Open evaluation protocols

Three protocols remain open and are reported explicitly without speculative estimates:

1. **Paired SemPlex full-duplex evaluation:** Cloud evaluation on **Full-Duplex-Bench v1.0** (392 open clips: backchannel, synthetic pause, interruption) and **v1.5** (498 clips: user interruption, user backchannel, talking to others, background speech; Lin et al., 2025, [arXiv:2503.04721](https://arxiv.org/abs/2503.04721)) plus **SimIF-Bench** (`know_eval`), running paired `on` vs. `off` against stock `PersonaPlex-7B-v1` under identical seeds, plus non-NaN FP8 Hopper drift checks (`fused_kl <= 0.001`), is executing and will be published upon completion.
2. **Delta-indexed memory salience study:** Longitudinal conversations annotated for factual durability, interpersonal significance, and speaker-relative surprise, grading Mahalanobis-normalized $\delta_t$ against transcript-only LLM importance on Recall@$k$, NDCG, and pairwise preference.
3. **Production two-call gate at scale:** Live socket verification across consecutive hangup/redial calls grading exact binary obligations (**returning recognized**, **new minted**, **zero misattribution**) and time-to-recognition ($t_2$) across months-long gaps and adversarial insertions.

---

## 6. Related Work

### 6.1 Per-speaker adaptive and probabilistic Bayesian verification models

ProsodySSM builds on an older lineage than x-vector clustering: per-speaker models adapted online that claim audio by explaining it. Evolutive HMMs ([Meignier et al., 2006](https://hal.science/hal-01318554/document)), VBx eigenvoice Bayesian HMMs ([Diez et al., 2018](https://www.isca-archive.org/odyssey_2018/diez18_odyssey.pdf); [Landini et al., 2022](https://doi.org/10.1016/j.csl.2021.101254)), incremental MAP GMM adaptation ([Soldi et al., 2016](https://doi.org/10.21437/Odyssey.2016-55), showing online adaptation cut DER from 22.4% to 18.7%), and UIS-RNN ([Zhang et al., 2019](https://arxiv.org/abs/1810.04719)) each maintain per-speaker state within one recording and discard it at session end. On the probabilistic scoring side, Kenny et al. (2013) introduced duration-aware PLDA, Silnova et al. (2020, [arXiv:2004.04096](https://arxiv.org/abs/2004.04096)) derived Two-Covariance probabilistic embeddings with within-session precision saturation (cutting DIHARD'19 DER from 25.12% to 20.95%), and Sholokhov et al. (2023, [arXiv:2302.09523](https://arxiv.org/abs/2302.09523)) showed spherical Two-Covariance back-ends reduce pooled multi-session VoxCeleb1 EER from 2.85% (cosine averaging) to 1.99%. ProsodySSM combines exact additive Two-Covariance folding with a strictly causal $O(1)$ neural acoustic clone that persists across calls.

### 6.2 Causal streaming speaker encoders and state-space models

Offline 2025–2026 speaker verification is led by large self-supervised foundation models (`w2v-BERT 2.0 + LoRA-MFA`, 586M, `0.15%` Vox1-O on VB2+VC2; Li et al., 2025, [arXiv:2510.04213](https://arxiv.org/abs/2510.04213)) and multi-stage 2D-to-1D spectral-temporal networks: `ReDimNet2-B6` (`0.29% / 0.52% / 0.99%` VC2; Yakovlev & Okhotnikov, 2026, [arXiv:2603.11841](https://arxiv.org/abs/2603.11841)), `C2D-ST` (`0.29% / 0.44% / 0.79%`; [Ham & Doan, Interspeech 2026](https://doi.org/10.21437/interspeech.2026-963)), and `MECT-B2` (`0.27% / 0.46% / 0.85%` VC2, `0.22% / 0.28% / 0.52%` VB2+VC2; Zheng et al., 2026, [arXiv:2609.24061](https://arxiv.org/abs/2609.24061)). Among streaming architectures, `MECT-B2-Causal` reaches `0.38% / 0.60% / 1.06%` at 100 ms chunks while retaining growing Transformer KV and pooling caches; `MASV` (Liu et al., 2024, [arXiv:2412.10989](https://arxiv.org/abs/2412.10989)) introduces Mamba blocks with local bidirectional context; and `FASTDIAR-Large` (Torgashov & Köpüklü, 2026, [arXiv:2610.02941](https://arxiv.org/abs/2610.02941)) achieves `1.51%` Vox1-E (`0.17×` RTF) at 80 ms shift by truncating context to a 2 s window (whereas sliding `ReDimNet2-B6-S` costs `4.60×` RTF). `CausalReDimMamba` adapts Mamba-3 (Lahoti et al., 2026, [arXiv:2603.15569](https://arxiv.org/abs/2603.15569)) and Mamba-2 SSD principles ([Dao & Gu, ICML 2024](https://arxiv.org/abs/2405.21060)) inside a strictly causal 2D-to-1D highway with exact $O(1)$ online log-sum-exp pooling, avoiding both MECT's growing caches and FASTDIAR's 2 s truncation cap.

### 6.3 Persistent speaker memory, cross-meeting attribution, and longitudinal drift

Longitudinal aging and channel drift severely degrade static speaker embeddings, documented across [Singh et al. (2023)](https://doi.org/10.21437/Interspeech.2023-2052), [Thienpondt et al. (2023)](https://doi.org/10.21437/Interspeech.2023-1868), `VoxAging` (Ai et al., Interspeech 2025, [arXiv:2505.21445](https://arxiv.org/abs/2505.21445)), `VoxKnesset` (Marmor et al., 2026, [arXiv:2603.01270](https://arxiv.org/abs/2603.01270), where the strongest model's EER doubles from `2.15%` to `4.58%` over 15 years), and `OpenSVBench` (Shangguan et al., 2026, [arXiv:2610.13760](https://arxiv.org/abs/2610.13760)). Streaming diarizers—`LS-EEND` ([Liang & Li, 2025](https://arxiv.org/abs/2410.06670)), `Streaming Sortformer` (Medennikov et al., Interspeech 2025, [arXiv:2507.18446](https://arxiv.org/abs/2507.18446)), `Nemotron 3 Diarization` (Medennikov et al., Nov 2026, [arXiv:2611.12246](https://arxiv.org/abs/2611.12246), 99M, 80 ms step), `G-STAR` (Peng et al., 2026, [arXiv:2603.10468](https://arxiv.org/abs/2603.10468)), and `eDIAR` (Jung et al., Nov 2026, [arXiv:2611.18529](https://arxiv.org/abs/2611.18529))—focus on single-session or archive clustering without persistent generative speaker state.

Three concurrent late-2026 works address persistent cross-session speaker memory: **EvoSpeakerMem / LoCoMo-ID** (Zhang et al., Oct 2026, [arXiv:2610.36713](https://arxiv.org/abs/2610.36713)) separates assignment from gated updates over static embeddings (`ECAPA` / `ReDimNet2`), documenting severe SMIIP-TV static drift (`29.8% → 55.6%` ECAPA rejection over 1 yr; `5.19% → 12.96%` ReDimNet2 rejection over 60–100d); **ThyVoice** (Vispute et al., Sep 2026, [arXiv:2609.39344](https://arxiv.org/abs/2609.39344)) introduces corpus-global `SI-cpWER` across 129 CHiME-8 NOTSOFAR meetings (`47.13` mean); and **VoxPolyMem** (Jia et al., Sep 2026, [arXiv:2609.32522](https://arxiv.org/abs/2609.32522)) maintains incremental multi-party memory (`85.0` VoxPolyBench). Earlier agent-memory systems (Generative Agents, [Park et al., 2023](https://arxiv.org/abs/2304.03442); MemGPT, [Packer et al., 2023](https://arxiv.org/abs/2310.08560)) retrieve text alone, while cognitive speech science (Palmeri, Goldinger, & Pisoni, 1993; Nygaard & Pisoni, 1998) establishes that talker-specific acoustic detail is intrinsically bound to lexical episodic traces. Unlike heuristic embedding-EMA stores, ProsodySSM trains a strictly causal $O(1)$ recurrent state paired with closed-form Two-Covariance generative Bayesian LLR.

### 6.4 Generative attribution and disentangled voice reconstruction

Classical GMM-UBM likelihood ratios (Reynolds et al., 2000) required cohort normalization to cancel content and channel variance, and recent deepfake detectors such as PVP (Xue et al., 2026, [arXiv:2605.17737](https://arxiv.org/abs/2605.17737)) score static per-phoneme GMM profiles. Reconstruction conditioned on speaker embeddings has been used as a training auxiliary discarded at test time ([Cho et al., 2020](https://arxiv.org/abs/2010.11221)). ProsodySSM deploys the null-normalized heteroscedastic reconstruction LLR itself as an exact additive quadratic verification statistic, incorporating content-synchronous multi-facet timbre modulation from `TVTSyn` (Quamer et al., 2026, [arXiv:2602.09389](https://arxiv.org/abs/2602.09389)) and discrete `FSQ` phonetic bottlenecks ([Mentzer et al., 2024](https://openreview.net/forum?id=8ishf9M9QY0)).

### 6.5 Full-duplex speech agents, formal dialogue semantics, and RLVR

Full-duplex conversational models such as `Moshi` ([Défossez et al., 2024](https://arxiv.org/abs/2410.00037)) and `PersonaPlex` (Roy et al., 2026, [arXiv:2602.06053](https://arxiv.org/abs/2602.06053)) evaluated on `Full-Duplex-Bench` (Lin et al., 2025, [arXiv:2503.04721](https://arxiv.org/abs/2503.04721)) achieve natural turn-taking and interruption handling (`DMOS 3.90`, `SSIM 0.57`) but lack cross-session acoustic identity and formal tool-execution guarantees. Our `prosody-semantics` / `prosody-gameboard` kernel grounds dialogue state in effect-driven compositional semantics (Bumford & Charlow, 2025, [arXiv:2504.00316](https://arxiv.org/abs/2504.00316)) and open scoped row types ([Toohey et al., POPL 2026](https://doi.org/10.1145/3776662)), while training both `SemPlex` (`Intent.Know`) and the `Reasoner` via verifiable multi-reward RL (`GDPO`, Liu et al., 2026, [arXiv:2601.05242](https://arxiv.org/abs/2601.05242); `CISPO`, MiniMax, 2025, [arXiv:2506.13585](https://arxiv.org/abs/2506.13585); `CHORD`, Zhang et al., 2025, [arXiv:2508.11408](https://arxiv.org/abs/2508.11408)).

---

## 7. Limitations, Deployed Gaps, and Falsifiers

### 7.1 Explicit falsifiers

Our claims remain strictly falsifiable by five concrete failure conditions:

1. **Fold divergence:** Any persisted lineage where $h_a + \sum_{a<j\le c}\delta_j$ diverges from stored $h_c$ beyond float rounding invalidates Claim 1.
2. **Lineage drift off speaker:** A persisted state whose accepted fold moves onto another voice without triggering write-gate refusal invalidates Claim 1.
3. **Persistence regression:** Any longitudinal benchmark where evolving $h^*$ underperforms cold fixed enrollment invalidates the persistent-state thesis.
4. **Memory salience null result:** If Mahalanobis-normalized $\delta_t$ fails to improve retrieval over transcript-only LLM importance (§5.7), the delta-indexed memory hypothesis fails.
5. **Memory or latency scaling with $T$:** Growth in VRAM or per-frame latency with elapsed stream duration $T$ at fixed concurrency $B$ falsifies the $O(1)$ systems guarantee.

### 7.2 Current limitations and deployed-vs-design narrowings

- **Pure decoder-only (`w_enc = 0`) calibration and cross-lingual coverage:** Our sub-2% VoxCeleb1-O/E/H checkpoint was trained on English-only VoxCeleb2 without offline teacher distillation and fuses the causal Mamba state prior with acoustic Fisher evidence inside Two-Covariance Bayesian LLR (`w_enc = 512`). Removing `w_enc` on that pre-TVTSyn decoder degrades raw single-clip EER, and cross-lingual CN-Celeb1.E sits at `25.35%`. Closing both gaps with our updated TVTSyn `GlobalTimbreMemory` + `_TimbreStateAdapter` decoder, frozen `ReDimNet2-B6` distillation, and multi-corpus training is actively underway.
- **Voice-prompt speech-loop readout negative result:** Earlier probing (`identity_latch`, 100 VoxCeleb2 speakers) established that priming PersonaPlex's speech loop directly from accumulated voice-prompt snapshots fails to latch generated speaker identity (retention stalls at `0.18` against a `0.30` cohort floor, median margin `−0.118`, Wilcoxon $p = 2.2 \times 10^{-12}$), even though controls confirmed the scorer (`0.668` vs. `0.386`), constructed voice prompts (`0.867`), and snapshot replay (`1.000`). Generative verification therefore rests strictly on `ProsodyGenerativeClone`'s quadratic acoustic LLR rather than PersonaPlex voice-prompt priming.
- **Deployed mechanism narrowings:** (a) The live decision gate uses a calibrated per-span threshold plus retroactive held-pool drain rather than multi-span Wald SPRT accumulation (Appendix A); (b) product storage currently retains one latest persisted state per speaker rather than per-revision immutable snapshots for arbitrary historical moment replay; and (c) Reasoner RLVR currently reaches `50.0%` admission on `resolve_entailed` (compared to `100.0%` on `resolve_tool_gate` and `resolve_unanswerable`), indicating headroom in multi-hop entailment curriculum scaling.
- **Acoustic identity boundary and biometric privacy:** Persistent acoustic state is a personalization and continuity substrate, never a sole legal authentication boundary (Appendix D). Voice states, anchors, transition logs, and derived indexes constitute sensitive biometric data requiring explicit enrollment, tenant isolation, encryption, and complete cascade deletion.

---

## Appendix A: Sequential Decision Theory and Correlation-Calibrated Wald SPRT

For an ordered audio span $X$ against open lane $s$ with lineage tip $h_s^*$ and additive Fisher evidence $E_X = (G_X, H_X)$, the correlation-calibrated per-lane log-evidence increment in nats is $\ell_s(X) = \tau \cdot \mathrm{LLR}(X \mid \phi_s^*)$, where $\tau = \tau_{\mathrm{sec}} / f_s$ discounts inter-frame correlation over the 25 Hz frame grid so frames are not over-counted as independent draws. Under Wald's Sequential Probability Ratio Test (Wald, 1947; Wald & Wolfowitz, 1948), each lane accumulates $\Lambda_s(t) = \sum_{k \le t} \ell_s(X_k)$. To hold the aggregate wrong-write probability across $N$ competing lanes below $\alpha$, the per-lane commit bar tightens to $B_{\mathrm{commit}}(N) = \log\big((1-\beta)N/\alpha\big)$ while rejection crosses $B_{\mathrm{reject}} = \log\big(\beta/(1-\alpha)\big)$. Recognition time is the first-passage of uniqueness:

$$
t_{\mathrm{rec}} = \min \left\{\, t :\ \exists!\, s,\ \Lambda_s(t) \ge \log\frac{(1-\beta)N}{\alpha} \ \wedge\ \forall\, s' \ne s,\ \Lambda_{s'}(t) \le \log\frac{\beta}{1-\alpha} \,\right\}
$$

By Wald–Wolfowitz optimality, no sequential rule achieves lower expected recognition latency at equal error rates, making conservative abstention the fastest safe policy.

## Appendix B: Conditional Lane Identifiability

Let $R(h)$ denote the support of audio observations reachable as valid continuations of speaker state $h$. If the reachable supports $\{R(h_s^*)\}_{s=1}^N$ of active lanes are pairwise disjoint, any incoming observation lies in at most one $R(h_s^*)$, ensuring at most one lane passes its calibrated absolute verification bar without cross-lane ranking or argmax. The write gate preserves purity inductively: every revision folded into lane $s$ is certified against $h_s^*$ prior to folding, while double-accept collisions hold and write to none.

## Appendix C: Corruption, Linear Curability, and Hold-and-Resolve

Because false assimilation corrupts subsequent comparisons symmetrically (turning true future turns into apparent impostors and impostors into apparent continuations), corruption prevention is inseparable from identity modeling. ProsodySSM combines five defenses: conservative write gating, indefinite holds on ambiguous spans, immutable committed history (zero destructive lane merges), Two-Covariance within-session precision saturation (capping single-call influence at $W$), and exact linear rollback via truncation of the append-only $\delta$ transition log.

## Appendix D: The Boundary of Acoustic Identity

If a synthetic voice clone matches the physical speaker's acoustic distribution across every observable feature, $p(x \mid \text{human } S) = p(x \mid \text{clone of } S)$, no purely acoustic verifier can distinguish physical origin from a single utterance. Persistent speaker state establishes trajectory continuity and personalization—and gains a testable dynamical advantage when replay attacks violate temporal plausibility—while high-stakes authorization requires orthogonal cryptographic or out-of-band verification enforced by `prosody-semantics` governance policies.

---

## References

- **Ai, Z., Bao, M., Chen, Z., Yang, Z., Li, X., & Xu, S.** (2025). VoxAging: Continuously Tracking Speaker Aging with a Large-Scale Longitudinal Dataset in English and Mandarin. *Proc. Interspeech*, 3648–3652. [arXiv:2505.21445](https://arxiv.org/abs/2505.21445).
- **Bumford, D., & Charlow, S.** (2025). Effect-driven interpretation: Functors for natural language composition. [arXiv:2504.00316](https://arxiv.org/abs/2504.00316).
- **Cho, J., Zelasko, P., Villalba, J., Watanabe, S., & Dehak, N.** (2020). Learning speaker embedding from text-to-speech. *Proc. Interspeech*. [arXiv:2010.11221](https://arxiv.org/abs/2010.11221).
- **Dao, T., & Gu, A.** (2024). Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality. *Proc. ICML (PMLR 235)*. [arXiv:2405.21060](https://arxiv.org/abs/2405.21060).
- **Défossez, A., Mazaré, L., Orsini, M., Royer, A., Pérez, P., Jégou, H., Grave, E., & Zeghidour, N.** (2024). Moshi: A speech-text foundation model for real-time dialogue. [arXiv:2410.00037](https://arxiv.org/abs/2410.00037).
- **Desplanques, B., Thienpondt, J., & Demuynck, K.** (2020). ECAPA-TDNN: Emphasized Channel Attention, Propagation and Aggregation in TDNN Based Speaker Verification. *Proc. Interspeech*, 3830–3834. [arXiv:2005.07143](https://arxiv.org/abs/2005.07143).
- **Diez, M., Burget, L., & Matějka, P.** (2018). Speaker diarization based on Bayesian HMM with eigenvoice priors. *Proc. Odyssey*, 147–154. [PDF](https://www.isca-archive.org/odyssey_2018/diez18_odyssey.pdf).
- **Gao, P., Yu, L., Wu, Y., & Li, J.** (2018). Low latency RNN inference with cellular batching. *Proc. EuroSys*. [doi:10.1145/3190508.3190541](https://doi.org/10.1145/3190508.3190541).
- **Gu, A., & Dao, T.** (2023). Mamba: Linear-time sequence modeling with selective state spaces. [arXiv:2312.00752](https://arxiv.org/abs/2312.00752).
- **Ham, S., & Doan, T.-P.** (2026). Continuous 2D Spectral–Temporal Transformer for Speaker Verification. *Proc. Interspeech*. [doi:10.21437/interspeech.2026-963](https://doi.org/10.21437/interspeech.2026-963).
- **Higham, N. J., Pranesh, S., & Zounon, M.** (2019). Squeezing a Matrix into Half Precision, with an Application to Solving Linear Systems. *SIAM Journal on Scientific Computing*, 41(4), A2536–A2551. [doi:10.1137/18M1229511](https://doi.org/10.1137/18M1229511).
- **Jia, W., Cheng, X., Zhang, Z., Fu, D., Li, L., & Chen, W.** (2026). Beyond Dyadic Memory: Interaction-Aware Multimodal Memory with Adaptive Agentic Retrieval for Multi-Party Spoken Conversations. [arXiv:2609.32522](https://arxiv.org/abs/2609.32522).
- **Jung, K., Kim, J., Lee, M., Shin, E., & Choo, J.** (2026). eDIAR: Training-Free Open-Speaker Streaming Diarization for Long Meetings and Large Archives via e-means. [arXiv:2611.18529](https://arxiv.org/abs/2611.18529).
- **Jung, Y., Yang, J.-Y., Kim, J.-H., Roh, J., Han, C. W., & Cho, H.-Y.** (2026). DAME: Duration-Aware Matryoshka Embedding for Duration-Robust Speaker Verification. [arXiv:2601.13999](https://arxiv.org/abs/2601.13999).
- **Kenny, P., Stafylakis, T., Ouellet, P., Alam, M. J., & Dumouchel, P.** (2013). PLDA for speaker verification with utterances of arbitrary duration. *Proc. IEEE ICASSP*, 7649–7653. [doi:10.1109/ICASSP.2013.6639151](https://doi.org/10.1109/ICASSP.2013.6639151).
- **Koluguri, N. R., Park, T., & Ginsburg, B.** (2022). TitaNet: Neural Model for Speaker Representation with 1D Depth-Wise Separable Convolutions and Global Context. *Proc. IEEE ICASSP*, 8102–8106. [arXiv:2110.04410](https://arxiv.org/abs/2110.04410).
- **Kwek, E., Liu, F., Zhang, R., & Yin, W.** (2026). CleanCodec: Efficient and Robust Speech Tokenization via Perceptually Guided Encoding. [arXiv:2606.04418](https://arxiv.org/abs/2606.04418).
- **Lahoti, A., Li, K. Y., Chen, B., Wang, C., Bick, A., Kolter, J. Z., Dao, T., & Gu, A.** (2026). Mamba-3: Improved Sequence Modeling using State Space Principles. *ICLR 2026*. [arXiv:2603.15569](https://arxiv.org/abs/2603.15569).
- **Landini, F., Profant, J., Diez, M., & Burget, L.** (2022). Bayesian HMM clustering of x-vector sequences (VBx) in speaker diarization: theory, implementation and analysis on standard tasks. *Computer Speech & Language*, 71, 101254. [doi:10.1016/j.csl.2021.101254](https://doi.org/10.1016/j.csl.2021.101254).
- **Li, Z., Cheng, M., & Li, M.** (2025). Enhancing Speaker Verification with w2v-BERT 2.0 and Knowledge Distillation guided Structured Pruning. [arXiv:2510.04213](https://arxiv.org/abs/2510.04213).
- **Liang, D., & Li, X.** (2025). LS-EEND: Long-form streaming end-to-end neural diarization with online attractor extraction. *IEEE/ACM TASLP*, 33, 3568–3581. [arXiv:2410.06670](https://arxiv.org/abs/2410.06670).
- **Lin, G.-T., Lian, J., Li, T., Wang, Q., Anumanchipalli, G., Liu, A. H., & Lee, H.-y.** (2025). Full-Duplex-Bench: A Benchmark to Evaluate Full-duplex Spoken Dialogue Models on Turn-taking Capabilities. [arXiv:2503.04721](https://arxiv.org/abs/2503.04721).
- **Liu, S.-Y., Dong, X., Lu, X., Diao, S., Belcak, P., Liu, M., Chen, M.-H., Yin, H., Wang, Y.-C. F., Cheng, K.-T., Choi, Y., Kautz, J., & Molchanov, P.** (2026). GDPO: Group reward-Decoupled Normalization Policy Optimization for Multi-reward RL Optimization. [arXiv:2601.05242](https://arxiv.org/abs/2601.05242).
- **Liu, Y., Wan, L., Huang, Y., Sun, M., Shi, Y., & Metze, F.** (2024). MASV: Speaker Verification with Global and Local Context Mamba. [arXiv:2412.10989](https://arxiv.org/abs/2412.10989).
- **Mahalanobis, P. C.** (1936). On the generalised distance in statistics. *Proc. National Institute of Sciences of India*, 2(1), 49–55.
- **Marmor, Y., Zulti, A., Krongauz, D., Gabet, A., Snapir, Y., Lifshitz, Y., & Segal, E.** (2026). VoxKnesset: A Large-Scale Longitudinal Hebrew Speech Dataset for Aging Speaker Modeling. [arXiv:2603.01270](https://arxiv.org/abs/2603.01270).
- **Medennikov, I., Park, T.-J., Wang, W., Huang, H., Dhawan, K., & Wang, J.** (2025). Streaming Sortformer: Speaker Cache-Based Online Speaker Diarization with Arrival-Time Ordering. *Proc. Interspeech*. [arXiv:2507.18446](https://arxiv.org/abs/2507.18446).
- **Medennikov, I., Park, T., Timofeeva, T., Huang, H., Polok, A., Kostandian, S., Wang, W., Gao, D., Balam, J., & Ginsburg, B.** (2026). Nemotron 3 Diarization: Advancing the Accuracy-Efficiency Frontier in Streaming Speaker Diarization. [arXiv:2611.12246](https://arxiv.org/abs/2611.12246).
- **Meignier, S., Moraru, D., Fredouille, C., Bonastre, J.-F., & Besacier, L.** (2006). Step-by-step and integrated approaches in broadcast news speaker diarization. *Computer Speech & Language*, 20(2–3), 303–330. [PDF](https://hal.science/hal-01318554/document).
- **Mentzer, F., Minnen, D., Agustsson, E., & Tschannen, M.** (2024). Finite Scalar Quantization: VQ-VAE Made Simple. *Proc. ICLR*. [OpenReview](https://openreview.net/forum?id=8ishf9M9QY0).
- **MiniMax.** (2025). MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention. [arXiv:2506.13585](https://arxiv.org/abs/2506.13585).
- **Nygaard, L. C., & Pisoni, D. B.** (1998). Talker-specific learning in speech perception. *Perception & Psychophysics*, 60(3), 355–376.
- **Packer, C., Fang, V., Patil, S. G., Lin, K., Wooders, S., & Gonzalez, J.** (2023). MemGPT: Towards LLMs as operating systems. [arXiv:2310.08560](https://arxiv.org/abs/2310.08560).
- **Palmeri, T. J., Goldinger, S. D., & Pisoni, D. B.** (1993). Episodic encoding of voice attributes and recognition memory for spoken words. *J. Exp. Psychol.: Learn. Mem. Cogn.*, 19(2), 309–328.
- **Park, J. S., O'Brien, J. C., Cai, C. J., Morris, M. R., Liang, P., & Bernstein, M. S.** (2023). Generative agents: Interactive simulacra of human behavior. *Proc. UIST*. [arXiv:2304.03442](https://arxiv.org/abs/2304.03442).
- **Peng, J., Chen, Z., Li, H., Wang, Y., Ma, D., Li, M., Du, Y., Xu, D., Yu, K., & Wang, S.** (2026). G-STAR: End-to-End Global Speaker-Tracking Attributed Recognition. [arXiv:2603.10468](https://arxiv.org/abs/2603.10468).
- **Quamer, W., Tseng, M.-R., Nasrallah, G., & Gutierrez-Osuna, R.** (2026). TVTSyn: Content-Synchronous Time-Varying Timbre for Streaming Voice Conversion and Anonymization. [arXiv:2602.09389](https://arxiv.org/abs/2602.09389).
- **Reynolds, D. A., Quatieri, T. F., & Dunn, R. B.** (2000). Speaker verification using adapted Gaussian mixture models. *Digital Signal Processing*, 10(1–3), 19–41.
- **Roy, R., Raiman, J., Lee, S.-g., Ene, T.-D., Kirby, R., Kim, S., Kim, J., & Catanzaro, B.** (2026). PersonaPlex: Voice and Role Control for Full Duplex Conversational Speech Models. [arXiv:2602.06053](https://arxiv.org/abs/2602.06053).
- **Shangguan, Q., Xu, B., & Wang, S.** (2026). OpenSVBench: Diagnosing Speaker Verification Generalization Across Deployment Scenarios. [arXiv:2610.13760](https://arxiv.org/abs/2610.13760).
- **Sholokhov, A., Kuzmin, N., Lee, K. A., & Chng, E. S.** (2023). Probabilistic Back-ends for Online Speaker Recognition and Clustering. [arXiv:2302.09523](https://arxiv.org/abs/2302.09523).
- **Silnova, A., Brümmer, N., Rohdin, J., Stafylakis, T., & Burget, L.** (2020). Probabilistic embeddings for speaker diarization. *Proc. Odyssey*. [arXiv:2004.04096](https://arxiv.org/abs/2004.04096).
- **Singh, V. P., Sahidullah, M., & Kinnunen, T.** (2023). Speaker verification across ages: Investigating deep speaker embedding sensitivity to age mismatch in enrollment and test speech. *Proc. Interspeech*, 1948–1952. [doi:10.21437/Interspeech.2023-2052](https://doi.org/10.21437/Interspeech.2023-2052).
- **Soldi, G., Todisco, M., Delgado, H., Beaugeant, C., & Evans, N.** (2016). Semi-supervised on-line speaker diarization for meeting data with incremental maximum a-posteriori adaptation. *Proc. Odyssey*, 377–384. [doi:10.21437/Odyssey.2016-55](https://doi.org/10.21437/Odyssey.2016-55).
- **Thakur, N. M., Yip, J. Q., & Chng, E. S.** (2025). Analysis of Speaker Verification Performance Trade-offs with Neural Audio Codec Transmission. [arXiv:2509.02771](https://arxiv.org/abs/2509.02771).
- **Thienpondt, J., Speksnijder, C. M., & Demuynck, K.** (2023). Behavioral analysis of pathological speaker embeddings of patients during oncological treatment of oral cancer. *Proc. Interspeech*, 4948–4952. [doi:10.21437/Interspeech.2023-1868](https://doi.org/10.21437/Interspeech.2023-1868).
- **Toohey, M., Chen, Y., Jamalzadeh, A., & Xie, N.** (2026). Extensible Data Types with Ad-Hoc Polymorphism. *Proc. ACM Program. Lang.*, 10(POPL), Article 20, 568–596. [doi:10.1145/3776662](https://doi.org/10.1145/3776662).
- **Torgashov, N., & Köpüklü, O.** (2026). FASTDIAR: FrAme-level speaker encoder for STreaming DIARization. [arXiv:2610.02941](https://arxiv.org/abs/2610.02941).
- **Vispute, S., Mishra, A., & Saxena, S.** (2026). Who Said What, and Will It Be Remembered? Evaluating Persistent Speaker Attribution Across Meetings. [arXiv:2609.39344](https://arxiv.org/abs/2609.39344).
- **Wald, A.** (1947). *Sequential Analysis*. Wiley.
- **Wald, A., & Wolfowitz, J.** (1948). Optimum character of the sequential probability ratio test. *Annals of Mathematical Statistics*, 19(3), 326–339.
- **Wen, Y., Liu, W., Weller, A., Raj, B., & Singh, R.** (2021). SphereFace2: Binary Classification is All You Need for Deep Face Recognition. *ICLR 2022*. [arXiv:2108.01513](https://arxiv.org/abs/2108.01513).
- **Xue, J., Zhang, T., Yi, Z., Huang, Y., Chai, Y., Zhang, Y., & Ren, Y.** (2026). Profiling the voice: Speaker-specific phoneme fingerprinting for speech deepfake detection. [arXiv:2605.17737](https://arxiv.org/abs/2605.17737).
- **Yakovlev, I., & Okhotnikov, A.** (2026). ReDimNet2: Scaling Speaker Verification via Time-Pooled Dimension Reshaping. *Proc. Interspeech*. [arXiv:2603.11841](https://arxiv.org/abs/2603.11841).
- **Zhang, A., Wang, Q., Zhu, Z., Paisley, J., & Wang, C.** (2019). Fully supervised speaker diarization. *Proc. IEEE ICASSP*, 6301–6305. [arXiv:1810.04719](https://arxiv.org/abs/1810.04719).
- **Zhang, W., Xie, Y., Sun, Y., Chen, Y., Wang, G., Li, Y., Ding, B., & Zhou, J.** (2025). On-Policy RL Meets Off-Policy Experts: Harmonizing Supervised Fine-Tuning and Reinforcement Learning via Dynamic Weighting. [arXiv:2508.11408](https://arxiv.org/abs/2508.11408).
- **Zhang, Y., Li, C., Xiao, B., Zeng, K., & Li, M.** (2026). From Voiceprints to User Entities: Online Speaker-Memory Construction for Multi-User Spoken Agents. [arXiv:2610.36713](https://arxiv.org/abs/2610.36713).
- **Zheng, Y., Peng, J., Zhang, C., Liu, J., & Wang, W.** (2026). MECT: Mixture of Experts with CNN-Transformer Network for Speaker verification. [arXiv:2609.24061](https://arxiv.org/abs/2609.24061).
