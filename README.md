# The Speaker Is the State

**A state-space architecture for persistent voice identity and delta-indexed
memory.**

External numbers are cited with their source. Our own numbers are reported
with the protocol that produced them.

---

## Abstract

An agent that has spoken with someone before should be able to continue from
what it already knows about how that person sounds. Speech-to-speech systems
hold nothing across sessions, and a transcript cannot carry the information
that a caller is quieter and flatter today than on their last three calls.
This paper represents a speaker as a fixed-dimensional recurrent state
advanced by that speaker's own audio, and derives identity, presence, and
significance as readouts of one trajectory. The state is the literal
accumulation of accepted increments, so the increment log is the object of
record and any historical state reproduces by folding. Continuous speech
resolves to one of three fates: extension of a unique known speaker's
trajectory, the birth of a new speaker, or a hold that moves nothing.
Membership asks which speaker's model explains the audio, and the authority
to fold a span into durable history is a decision separate from routing it.
The arithmetic half of the thesis is exact and the serving system runs it end
to end on live calls. Whether the learned recurrence keeps a fold on one
voice at speaker scale is open. This paper states the protocols that grade
it, the numbers measured to date, and the observations that would falsify it.

## 1. The persistence problem

### 1.1 What a transcript cannot carry

Speech-to-speech models are stateless across sessions. They hold nothing
about who they are talking to, how that person sounded last week, or what has
changed since. Text memory leaves the gap open: a transcript records what was
said, and the information that someone is quieter and flatter than they were
on their last three calls dies in transcription.

The object that closes the gap is a per-speaker acoustic baseline that
persists. Once that object exists, the useful outputs are all relative to it
(*this person just got louder than their own baseline*, *this moment is
unlike how this person usually sounds*), and a system whose state dies with
the recording can express none of them.

### 1.2 The two-call persistence test

The smallest scenario that requires the object is two consecutive calls.
Call A carries speakers S and X. Call B carries S and Z. At the end of Call A
the system persists a state for S and a state for X. At the start of Call B,
retrieval loads plausible historical states, incoming speech from S must
continue the stored state for S, and speech from Z must open a new speaker.
Every claim in this paper is ultimately about that topology at scale and
under adversarial variation. Section 6.3 runs it as a graded protocol, and
its production instance is the release gate for the product.

### 1.3 Attribution is an authorization problem

Two consequences follow from persistence, and they set the whole design.

**Routing is safety-critical.** If audio from speaker B advances speaker A's
baseline, A's baseline is permanently wrong in a way no later evidence
repairs. Deciding whose state a span may advance is an authorization
decision.

**Who-spoke-when is a byproduct.** The diarization timeline is a readout of
where audio was authorized. Diarization error rate measures a different
property, and the quantity graded here is accuracy over committed
attributions.

### 1.4 Vocabulary

The paper uses these terms in exactly these senses.

- **Frame.** One 80 ms hop of a frozen neural audio codec: a continuous
  512-dimensional latent at 12.5 Hz, roughly one phoneme of acoustic
  content. A frame is an input tick and carries no decision.
- **Step.** One update of the recurrence on one speaker, given one frame.
- **Lane.** One speaker's trajectory inside a conversation: a fixed-size
  recurrent state plus the append-only log of audio accepted into it. A lane
  that has been resolved to a person is that person's lineage.
- **Speaker state.** The recurrent tensors themselves, persisted and keyed to
  a person. This is the object that carries identity and memory across calls.
- **Voiceprint.** A 256-dimensional unit-norm embedding read off the audio by
  a separate head. Its one job is retrieval: it fetches the candidate
  persisted states for a person. Membership is judged by the speaker state
  itself (§4.1).
- **Clone.** The generative readout of a speaker state: the state, decoded,
  reconstructs that person's voice.
- **State write.** The model accepting a span of audio for one speaker. The
  span folds into that speaker's recurrent state, and the resulting state
  change is preserved as durable history.
- **Write gate.** The policy that authorizes a state write. It runs after
  membership is verified, so routing a span and folding it are two decisions.
- **Hold.** The model waiting. Recurrence continues on the audio clock, and
  the span advances no speaker state and enters no history until evidence
  resolves it.
- **Commit.** A model verdict that attributes a span to one lane and
  publishes the fact. Committed facts cross the product wire. Confidence,
  probability, similarity, and score values stay inside the model and its
  evaluation artifacts.

## 2. Two claims

The paper makes two claims and keeps them separate, because they differ in
kind and in how they could fail.

**Claim 1, the trajectory claim.** *For any continuous speech
\(A = (x_{t_0}, \dots, x_{t_n})\), the trajectory of \(A\) resolves to
exactly one of three fates: extension of a unique known speaker's acoustic
trajectory, the birth of a new speaker, or nothing.* There is no fourth fate
and no forced assignment. The falsifiable core of claim 1 is the **fold
identity**: a speaker's state is the literal accumulation of accepted
increments,

```text
h_c = h_a + Σ_{a<j≤c} δ_j        for every interval a < c along a lane,
```

with \(\delta_j = h_j - h_{j-1}\) and \(h_0 = 0\) the fixed origin every lane
departs from. The append-only δ log is the object of record, every checkpoint
is a derived cache of a partial sum, and any historical state reproduces by
folding. The person is the whole trajectory \(h_0 \to h_f\): one unique
speech folded from birth to the current tip.

**Claim 2, the system claim.** *Claim 1 is realizable as a serving product,
and the realization is the stack of §5:* continuous full-duplex audio through
a frozen Mimi codec on the 80 ms grid, Sortformer-bounded speaker spans
feeding the recurrent step, one fixed-size ProsodySSM recurrent state per
speaker lane, PersonaPlex as the agent's speaking loop, colocated Nemotron
words on the same recurrent pass, a write gate that separates routing from
state-write authority, and a persistent registry of states, increments, and
memory events.

Claim 1 is the thesis and claim 2 is the realization. Claim 1 would stand
with a different codec, a different span bounder, and a different speech
model. Claim 2 is the machinery that makes claim 1 observable, measurable,
and useful on a live call.

The evidence splits along the same seam. The arithmetic of claim 1 is exact,
and the serving construction of claim 2 runs. The learned property, that the
recurrence keeps a fold on one voice as it accumulates, is under test.
Section 6.1 states which parts are settled by construction, which are
measured, and which remain open.

## 3. The speaker as a trajectory

> **Identity is the invariant lineage of a speaker-conditioned dynamical
> system; memory is the timestamped sequence of accepted state revisions
> along that lineage.**

### 3.1 One recurrence, four readouts

Let speaker \(i\) carry a fixed-dimensional state \(h_i(t)\in\mathbb{R}^d\),
advanced once per frame by a learned transition:

```text
h_i(t) = f(h_i(t−1), x_t),        h_i(0) = 0
```

Every lane opens at the same origin, fresh zeros, so two states differ only
because the audio folded into them differs. Identity lives entirely in the
trajectory and none of it lives in the initialization.

That state does two jobs at once. \(h_i(t)\) is the persistent
representation of person \(i\) as inferred from speech, and the increment
\(\delta_i(t) = h_i(t) - h_i(t-1)\) is what the newest observation caused the
model to revise about that person. If the dynamics learn the right
invariants, the magnitude and structure of \(\delta_i(t)\) are a candidate
significance signal for memory: an identity-conditioned innovation measured
against speaker \(i\)'s own transition geometry (§5.4, §6.4).

Writing \(h_t\) for \(h_i(t)\) on the active lane, the one trajectory has
four first-class readouts:

```text
h₀                      origin record: the fixed zero origin, immutable
h_t                     the fold of everything accepted so far
s_t = h_t − h₀          presence: where the speaker is relative to themselves
δ_t = h_t − h_{t−1}     the increment: what this moment moved
```

\(\delta_t\) is one object in three roles: significance signal, memory key,
and live event. It is computable only inside the model that has been carrying
the speaker's state, because computing it requires both the baseline and the
time. No downstream layer can reconstruct it from embeddings or acoustic
features.

\(h_t\) is a compressed sufficient statistic of the accepted acoustic
history, and its dimension \(d\) never grows. What expands as evidence is
assimilated is the model's supported distribution over legitimate future
realizations of that speaker. A clone at time \(t\) is a sample from a
conditional generator \(G(h_t,\varepsilon)\). The recurrent step widens the
support around the person's real variation while every other speaker's
realizations stay outside it, and the state dimension stays fixed.

The system has exactly two clocks. The 80 ms frame is the **step clock**. A
model-committed span supplies the **commit clock**, where decisions and
reports land. Speech presence timestamps that span. Recurrence and response
generation stay continuous, and model-committed spans are the unit of
decision.

### 3.2 The fold identity

The falsifiable core of claim 1 is that the state is the literal accumulation
of the accepted increments. The step form defines the increment,
\(h_t = h_{t-1} + \delta_t\), and induction gives the accumulated and
interval forms:

```text
h_n = h_0 + Σ_{j≤n} δ_j
h_c = h_a + Σ_{a<j≤c} δ_j        for any a < c along a lane
```

The proof is one substitution. The sum telescopes, every interior term
cancels exactly once, and \(h_0\) fixes the constant, so the delta map and
the partial-sum map are inverse bijections between state sequences and
increment sequences. The companion proof, that a lane's routing is unique
under the separation condition, is given in
[Appendix B](#appendix-b-conditional-lane-identifiability). Four consequences
carry the weight:

- **Exact replay.** Any historical state is
  \(h_k = h_0 + \sum_{j \le k} \delta_j\). Provenance, rollback, and forensic
  inspection each cost one partial sum with zero approximation error.
- **Corruption is linear, so it is exactly curable.** A bad \(\delta_j\)
  shifts every later state by the same vector. A false assimilation poisons
  the future through exactly that shift, and rollback to the last trusted
  state is truncation of the sum at \(j-1\).
- **The archive grows and the state does not.** \(h_t\) stays in
  \(\mathbb{R}^d\) for the life of the speaker while the log carries the
  growth. The state is the compressed sufficient statistic and the log is the
  lossless history.
- **The interval is a recurrence.** An intermediate state \(h_b\) carries
  zero extra information, because the log segment reproduces it exactly.
  Checkpoints cache partial sums to bound replay cost, and the log remains
  the object of record.

The identity is arithmetic over whatever log exists. The claim under test is
stronger: the serving recurrence's accepted increments form a log over which
the identity holds on real speech, and the trajectory it accumulates stays
one voice from origin to tip. The first half is a systems property of the
construction: one recurrence, one write rule, append-only storage. The second
half is the learned property, and it is the one that can fail.

### 3.3 The trichotomy

**Claim 1, stated.** *For any continuous speech
\(A = (x_{t_0}, \dots, x_{t_n})\), exactly one of the following obtains:*

1. **Extension.** *There is a unique known speaker \(S\) whose lane accepts
   \(A\): the fold of \(A\) commits to the lane whose lineage is \(S\), and
   \(A\)'s increments append to \(S\)'s log.*
2. **Birth.** *\(A\) is a new speaker. A lane conceived at the origin as a
   held run is certified self-consistent at the run's close, and \(A\)
   becomes its first fold.*
3. **Nothing.** *\(A\) holds. No lane accepts it, no state moves, nothing
   persists.*

Uniqueness in case 1 is a conditional theorem, given in Appendix B: under
pairwise-disjoint reachable supports an observation has at most one claimant
lane, so the system never ranks two claimants. Birth in case 2 is the
zero-claimant case resolved by self-consistency: the run's first half, read
as a profile, reconstructs its second half. A run that fails certification is
never born and nothing persists.

The hold in case 3 is a legal state with no deadline. A held run lives until
the evidence resolves, is born when self-consistency is decisive, and dies
when it becomes clear the run is not identity speech, at whatever frame that
clarity arrives. The frame grid orders these events and no duration triggers
them.

### 3.4 The comparator is the current tip

A lane is a voice-clone trajectory, and membership means *this span lies on
the one true trajectory of this voice*. The judge is the current consolidated
state \(h^*\), the tip of that speaker's accepted revisions. The clone at
\(t_{40}\) is the trajectory of the clone at \(t_{0}\), so verification keys
against the tip: pulling genuine longitudinal change back toward a frozen
copy of the first seconds would prevent the recurrence from serving as
memory. \(h_0\) stays immutable as the origin record for provenance and
audit, and \(h^*\) is the comparator.

This is a design ruling with a measurable consequence, graded by identity
retention under drift without increased false assimilation (§6.3). Section
8.3 records where the deployed cross-call path still admits a speaker by an
enrollment-time key before the lineage tip is consulted.

## 4. Membership and state-write authority

Claim 1 says continuous speech resolves to extension, birth, or a hold. This
section gives the mechanism that resolves it and the policy that decides what
may be folded into durable history.

### 4.1 Membership is generative

A speaker state conditions a voice-reconstruction decoder, so the state *is*
the voice clone. The native question is therefore **whose model explains this
audio**, and the answer is computed per lane and absolutely: every open lane
answers on its own, with no cross-lane comparison, no argmax over lanes, and
no nearest-match fallback. Exclusivity is carried by the uniqueness of the
clone (Appendix B) and adjudicated by no router.

### 4.2 The scoring form and its normalizer

Scoring reconstructs the audio under a candidate speaker's conditioning and
subtracts the error of reconstructing it under a zero conditioning that knows
nothing about any voice. For a graded trial over two sides:

```text
score(a, b) = −½ [ (err(a | profile_b) − err(a | profile_∅))
                 + (err(b | profile_a) − err(b | profile_∅)) ]
```

Same speaker: the conditioning explains the clip far better than knowing
nothing about the voice, and the delta sits strongly negative. Different
speakers: the impostor conditioning rebuilds the wrong voice, misleads the
decoder, and the delta turns positive.

The subtraction is the control for the classical failure mode of likelihood
attribution. Content, channel, and difficulty are properties of the clip, so
they cancel inside the difference, and no cohort normalization afterward is
required. The null row is what keeps that control honest. A normalizer folded
from the judged clip would read the clip's content along with its voice, an
advantage no candidate could overcome, and every true trial would pin on the
wrong side of a false-accept-bounded bar. The null reads none of the judged
frames, so a hard clip does not read as an impostor and a true clip reads as
its speaker.

In serving, the same delta is stated per lane. For each ordered audio
observation, every open lane reconstructs the span's latents under its own
current state and under a zero-state lane that has heard no one, and passes
when the difference clears the calibrated bar. Per-frame measured acoustics
(level, pitch, spectral tilt) are handed to the decoder separately. Without
them, the speaker conditioning becomes the only route to loudness and learns
the microphone gain in place of the voice.

Calibration is a published operating point. The accept bar is calibrated
against measured impostor trials under the product's own trial shape (§6.2)
and ships as an artifact beside the checkpoint, scoped to that checkpoint the
same way the embedding space is. Mutable memory never touches the
calibration, so the judge and its bar freeze together.

Cosine over the same vectors is retained as a diagnostic row, because the
published ladder is scored that way and comparability matters. There is
direct evidence for why it cannot be the decision rule: measured on a
cross-session identification pool, impostor best-match cosine sat at a median
of 0.976 and a fixed threshold admitted everyone (false-accept rate 1.0),
while the score *ordering* still carried signal. That is a geometry failure
of cosine on this space, and it says nothing about whether the space is
empty.

Implementation: the per-lane serving form is `LaneVerifier` in
`prosody_ssm/diarization.py`, and the graded trial protocol is
`training/eval_identity.py`, which scores every trial with the same serving
delta. The deployment also carries a geometric test over the same trajectory
readout, `CosineVerifier`, and runs whichever test the request names. Every
verdict reports the mechanism that produced it, so a measurement is always
attributable to the test that ran. The claim of this section is the generative
mechanism, and a verdict from the geometric test is never evidence for it.

### 4.3 The atomic arbiter

The arbiter converts the independent per-lane verdicts into exactly one
outcome for the span:

- Exactly one lane over its accept bar commits the span.
- Zero lanes accepting mints a new provisional lane that the span owns alone.
- Two or more lanes accepting advances no lane, holds the span, and flags the
  accepting lanes as a clone-uniqueness violation.

Double-accept is a monitored anomaly with a measured rate, and that rate is
part of the safety case. Routing cost scales with the number of active lanes
and is independent of history length.

### 4.4 The write gate

**Verified membership grants state-write authority.** This is the primitive.
A baseline poisoned with another voice is a permanent product failure and a
held segment is repairable, so routing a span and authorizing it to move a
speaker's state are two decisions, and the second one is conservative.

- **Decisions happen at committed-span rate**, on model-bounded spans. Fixed
  one-second chunks are transport windows. The commit asks one bounded
  question: is this voice one of the lanes already open in *this*
  conversation, or new.
- **Scope is bounded by conversation structure**: two to four active voices
  plus whatever known speakers were preloaded. An exchange implies two
  voices, and a barge-in implies another. The task stays the bounded roster
  of the call, and background voices never cross the presence gate.
- **The decision is per-lane generative verification** (§4.1). The
  segment-rate recurrence's new-voice evidence is a zero-authority hint: it
  routes provisional in-flight reporting and authorizes nothing. Novelty is
  the complement of verification, so a new lane is what remains when every
  lane rejects.
- **Three outcomes.** A span is committed by the one lane that verified it,
  held (no lane, no state moved, no history written), or seeded into a new
  provisional lane. There is no nearest-lane fallback. Held spans are
  re-routed against the firmer book as the conversation supplies evidence,
  and reported late in place of reported wrong.
- **Committed history is immutable.** Attribution at *t* stands at *t+n*.
  Lanes are append-only, with no merges, no reindexing, and no reassignment.

The insight that makes this affordable: *"never wrong once committed"* does
not require a perfect classifier. It requires a conservative gate plus
retroactive resolution. Abstention converts classifier imperfection into
**latency**, which is the one currency the product can spend.

> **Identity invariant under uncertainty:** uncertain evidence may fail to
> update a speaker, and it must not silently rewrite that speaker. False
> rejection is recoverable. False assimilation can poison the future.

### 4.5 Recognition time and the decision rule

**t_recognition** is a first-passage time: the first moment the uniqueness
condition holds, when this lane's clone explains the trajectory's spans and
every other lane's clone fails to. Before t_recognition a lane is
provisional. From t_recognition onward there is one true trajectory, extended
only by write-gated steps.

**The t₂ bet** is the latency claim. After a few hundred recurrence steps in
a new call, the accumulated evidence must be decisive or held, with no forced
verdict. The question is model selection over trajectories, *which model
explains the last few hundred steps*, and that is why it can resolve at
conversational timescale when point matching cannot. The bet does not require
being right at t₂ on every call. It requires being decisive or held at t₂, and
it is graded by early-call decision accuracy, time-to-recognition on the
identity event, and the reconstruction eval that certifies uniqueness (§6).

The settled decision rule is sequential, Wald's SPRT, with bars derived from
the product's wrong-write budget. Appendix A gives that derivation. The
deployed rule is a one-shot calibrated threshold per span, with the held pool
and its retroactive drain standing in for accumulation across spans (§8.3).

## 5. The serving system

Claim 2 is that the resolution runs as a product: a full-duplex voice agent
with persistent speaker memory. Returning speakers resume their state into
the conversation. That state is their identity, and diarization is its
timestamped lane readout.

### 5.1 The model path

Five components share one gateway socket and one clock.

- **Frozen Mimi** encodes 16 kHz audio to continuous 512-dimensional latents
  at 12.5 Hz. The 80 ms frame is the only clock.
- **ProsodySSM** carries one fixed-size recurrent state per speaker lane and
  advances it on every frame. Identity, memory, presence, and significance
  are readouts of that state (§3.1).
- **The colocated streaming Sortformer** bounds speaker spans on the same
  80 ms grid. Each bounded span is offered to the open identity lanes, and
  each committed span advances its lane's state. The diarizer supplies the
  segment boundary and the recurrence supplies the identity.
- **The colocated Nemotron streaming ASR** supplies words on the same
  recurrent pass, lane-attributed, with session-absolute times.
- **PersonaPlex** is the agent's speaking loop: a Moshi-architecture speech
  LM primed at session start with a voice prompt and a role prompt.
  ProsodySSM state supplies identity, memory, and speaker-relative
  measurement to the speech loop, and response timing emerges from continuous
  generation.

The production LiveKit worker runs this bridge with turn detection disabled,
a compatibility declaration that installs no mechanism.

A personal voice agent built conventionally treats speech as transient
transport to text: diarization assigns recording-local labels, verification
compares mostly static embeddings, and agent memory stores textual facts
after the audio is discarded. The primitive here is a speaker represented as
a fixed-dimensional dynamical state. Each lane claims audio by explaining it
through an absolute generative membership test, the write gate decides whether
the audio may advance the lane, every accepted step is logged with its
timestamp and provenance, and the few decisive excursions commit as memory
events carrying the words spoken at that moment.

### 5.2 Continuous audio is the only clock

Every 80 ms frame advances the recurrence, and every model chunk reaches the
outer speaker recurrence in order. Speech presence is an acoustic measurement
beside that recurrence. It does not open or close a segment, gate a state
update, or create a response boundary.

The outer recurrence reads the current speaker readout and the active lane
states, including states preloaded for known speakers, then commits one of
the three fates of claim 1. A commitment can carry a retrodictive audio
timestamp, which reports where the evidence began. It does not clock the
recurrence.

Once the arbiter commits audio to a lane, the scheduler selects that lane's
inner state for the following splice. The call-local state adapts at
model-step rate behind the write gate, and the persistent lineage receives
consolidated revisions written at session end for resolved speakers.

### 5.3 The persistent registry

For each speaker the registry stores four things: the **origin record**
\(h_0\) (zeros, immutable, the anchor for provenance and for the telescoping
identity of §3.2), the **current consolidated state** \(h^*\) (the tip of
accepted revisions, the judge every new span is verified against), the
accepted state revisions persisted across sessions, and the **transition
log**. The live state stays fixed-dimensional. The archive is allowed to grow
because it is memory, held outside the recurrent context.

The transition log is mechanical event sourcing: one record per accepted
step, (δⱼ, tⱼ, verdict, provenance). The fold identity makes the log
sufficient, since \(h_n = h_0 + \Sigma\delta_j\) reconstructs any historical
state exactly. That gives provenance, rollback, branching, and forensic
inspection when a lane is suspected of corruption, and periodic snapshots
bound replay cost without changing the logical history. The increments are the
memory in full, and the memory events of §5.4 are the few decisive excursions
the product surfaces from them. The write-gate verdict lives in the log, and
no confidence score enters the memory record or the product wire.

Persisted state is scoped to the checkpoint that wrote it. A state vector is
meaningful only to the weights that produced it, so every stored state carries
a checkpoint fingerprint and a mismatch refuses to resume. Folding a foreign
trajectory would poison the lineage at the origin. Voiceprint records carry
the same scoping, so profiles stored under one checkpoint never match
embeddings from another.

Known speakers preload at session start, and a recognized return resumes
\(h^*\) so the conversation continues the lineage instead of starting a
stranger from zero. A new call is a hypothesis test: the preloaded state is a
hypothesis, and the decision is model selection between extending the lineage
and minting a new anonymous person. A minted duplicate is repairable. A forced
match is permanent. Section 8.3 records the two respects in which the deployed
registry is narrower than this description: which object admits a returning
person, and how far back a stored state supports replay.

### 5.4 Memory events and delta-indexed retrieval

A memory event is a decisive excursion of δ_t against a resolved person's
baseline, with an onset, a duration, a shape, and a resolution, committed by
the model and timestamped retrodictively at its onset:

```text
m_{s,k} = (s, t_k, δ_k, y_k, ρ_k)
```

where \(y_k\) is the transcript aligned to the excursion, its semantic
payload, and \(\rho_k\) the pointer to the state snapshot that makes the
moment replayable: load the snapshot, step forward, and see what the model
saw. The event says: *assimilating this moment changed the system's model of
s by δₖ, while s said yₖ.* A textually ordinary phrase, "I'm fine", becomes
important when it coincides with an unusual state innovation for that
speaker.

**Salience is innovation against the speaker's own transition geometry**,
formalized as Mahalanobis distance under the lane's own transition
covariance. No channel machinery is needed, because a microphone change,
clipping, or packet loss never commits: the write gate refuses dirty spans
upstream of memory. The hypothesis stays precisely stated and falsifiable:
**an identity-conditioned innovation adds retrieval value beyond
transcript-only importance** (§6.4). That is a stronger statement than "large
delta equals important event."

**Retrieval runs two independent routes.** The first is significance
discounted by recency, so a recent moderate excursion outranks an ancient one
and an old memory must have been a large move to still surface. The second is
semantic similarity over the event's words. A durable explicit fact scores on
semantics even with a small delta, and a terse utterance scores because the
speaker moved sharply against their own baseline. Retrieval returns the
moments themselves: utterance, state, delta. No digests.

The binding between words and delta is a systems fact. Because the speaker
recurrence and the ASR recurrence execute in the same scheduler pass (§5.5),
a transcript word is born already bound to the state trajectory that was
advancing while it was spoken. A memory event carries its words at the moment
of its δ, and retrieval never searches transcripts. The join between *what
was said* and *what it moved* happens at emission time inside the scheduler.
Transcript retrieval must summarize everything and join at query time,
because it has no signal for what mattered. Here the join is free and the
index is δ.

### 5.5 The state-splicing runtime

Long-lived voice sessions are asynchronous. A Transformer serving stack
represents that divergence as differently-sized KV caches. A recurrent
speaker service exposes one fixed-shape state per lane instead: the scheduler
**gathers** arbitrary lane states and next observations into dense matrices,
executes **one shared recurrent step**, and **scatters** the updated rows
back to their owners.

This is the same scheduling move as cellular batching for low-latency RNN
inference (Gao et al., EuroSys 2018) and cache-aware batching for streaming
ASR, with one difference that is the point: what rides the shared step here
is the **speaker state**, and the colocated ASR's caches ride the same
dispatch. One coalescing event drives two recurrences. Lanes that ask for
words step the ASR's encoder and decoder caches inside the same executor
slot, with no padding (a lane joins a pass only with a full grid chunk
buffered, so every pass is equal-length by construction) and with first steps
grouped apart from continuations, because a first step must keep its zero
cache. Cache-aware ASR batching splices a transcriber's state. This system
splices the person.

The honest complexity comparison: full attention is quadratic in sequence
length and KV caches grow linearly with history, while this service uses
O(Bd) live state and O(B·C_F(d)) work per tick, independent of each lane's
elapsed history. The defensible systems claim is bounded live state and
history-independent step shape. GPU efficiency still depends on batch
occupancy, kernel shape, and scheduler overhead (§6.5). Storage tiers: hot
live state on GPU, warm recent deltas and transcripts in low-latency storage,
cold history in archival storage with snapshot compaction.

### 5.6 Implementation

**Substrate.** 16 kHz audio is encoded by a frozen Mimi codec to continuous
512-channel latents at 12.5 Hz. The pre-quantization latent is the input,
because the quantizer exists to compress for token prediction and measurement
needs the manifold quantization discards. The codec's reconstruction
objective guarantees the latents retain pitch contour, voice quality, timing,
breath, and room. Recognition front ends are trained under the opposite
pressure and have learned to delete exactly the variation being measured.
Frame economy is the second reason: 12.5 frames per second against roughly
100 for a 10 ms mel hop is what makes a recurrent model affordable per
voice-second. The theory is codec-agnostic and the implementation is Mimi's.

**Trunk.** Six Mamba blocks at width 512, state size 128, no attention. A one
second chunk is 13 frames. Two things leave the trunk: the measurement heads
for this chunk, and the recurrent state the next chunk inherits. Selectivity
is what lets the model learn what to forget, so silence and filler decay
while sustained change accumulates.

**The baseline is the state.** Per-voice state is fixed size (the convolution
window and SSM state for each block, roughly 1.6 MB in bf16) and identical in
minute one and minute ninety. It is a plain tensor: sliceable, stackable,
checkpointable, movable between replicas mid-call. An attention model at the
same depth and frame clock would carry a KV cache growing with every frame it
had ever seen.

**Drift is state, and identity is the trajectory.** Microphone distance,
vocal effort, emotion, and speaking rate move a lane's state forward. They
are what the memory *measures*, and none of them is evidence of a new
speaker. The distinction exists because the baseline is a trajectory. A fixed
centroid could not express it.

**The profile head.** A separate head reads the frozen latents and produces
one 256-dimensional unit-norm voiceprint per segment: three dilated masked
convolution stages (roughly 0.7 s of context per frame), attentive statistics
pooling that keeps both centre and spread, then a projection. It never touches
the recurrent state, so it is the same function of audio on a live stream and
on an uploaded file. GroupNorm throughout, because batch statistics would make
one clip's voiceprint a function of whichever clips shared its batch. The
voiceprint retrieves candidate persisted states. The recurrent state judges
membership and carries identity.

## 6. Evaluation

Every number in this section is reported beside the protocol that produced
it. Artifacts per run: `eval.json`, `identity_verification.json` with the lane
calibration sidecar, `jarvis_probe.json`, `vox1o.json`, and the split manifest
under the run's prefix. Corpus-slice diagnostics run on demand from their own
modules, and a run's grade never waits on a diagnostic.

### 6.1 Evidence tiers

The claims of this paper sit at different levels of evidence, and each one is
marked. Some are proved by construction, some are measured under a stated
protocol, some remain open, and a few describe a design whose deployed
mechanism is currently narrower (§8.3).

| Statement | Tier | Basis |
| --- | --- | --- |
| The fold identity, exact replay, linear curability | Proved by construction; measured | Telescoping sum; discrete proofs in [README.md](README.md) §3; confirmed through the persistence boundary by the `state_prediction` probe, exact on all 100 speakers (§6.2) |
| Training and serving run the same fold | Measured | Batched training fold equals per-lane serving fold to float32 rounding (rtol \(10^{-4}\), atol \(10^{-6}\)) across checkpoint segment boundaries and mixed lane lengths |
| Constant-size online state; history-independent step shape | Architectural guarantee | \(d\) fixed by construction; graded end to end by §6.5 |
| Lane uniqueness under separation | Conditional theorem | Appendix B; the collision rate of §6.2 measures the distance to the precondition |
| Generative delta as the verification rule | Measured, early | Vox1-O zero-shot rows, the product protocol, and the internal control head-to-head of §6.2 |
| Cosine cannot serve as the decision rule on this space | Measured | Impostor best-match cosine median 0.976 with false-accept rate 1.0 on a cross-session identification pool |
| The clone invariant along a fold at speaker scale | Open | Graded only by `reconstruction_eer`, `recon_separation_rel`, and the jarvis probe. No completed run has certified it at the scale this paper asks |
| Cross-session persistence on the production path | Open | The two-call test of §6.3, ending on the live production probe, which is the release-relevant read |
| Identity-conditioned innovation adds retrieval value | Open hypothesis | Protocol defined in §6.4; unsupported until it survives a transcript-semantics control |
| Sequential evidence accumulation across spans | Stated, deployed narrower | Appendix A derives the rule; the deployed decision is one calibrated threshold per span (§8.3) |
| Moment-scoped replay of a stored state | Stated, deployed narrower | The fold identity supports it; product storage keeps one state per person, so replay reaches the latest fold (§8.3) |

Per-epoch training metrics are not evidence for the clone invariant. Its
generative evidence currently rests on the reconstruction-decoder grading
alone (`reconstruction_eer`, `recon_separation_rel`, and the jarvis probe);
the measured alternative readout, priming the speech loop from accumulated
voice-prompt snapshots, does not latch the generated voice to the caller
(§8.4). The measured numbers to date are early: reconstruction EER 0.165 on
the in-run probe family, a zero-shot VoxCeleb1-O anchor of reconstruction
EER 32.65% against cosine 30.85% over 37,611 trials (§6.2), a head-to-head
win over the WeSpeaker ResNet34 control on the internal trial shape,
8.30% against 10.35% EER over 20,000 identical trials (§6.2), and coverage
at the bounded-false-accept operating point of 0.0025 on the last completed
run, which graded an untrained margin.

### 6.2 Identity

**The product protocol.** Production never compares two cold clips. A person
is a live lane and fresh audio is a continuous-speech span, so the graded
trial builds exactly that, with the serving objects themselves. Enrollment
advances a real lane over a first session's spans by the serving update rule,
so the baseline is the state the lane reached with the evidence counted behind
it. Probes come from the identity's *other* sessions, so the recording channel
cannot answer for the voice. Each probe span is judged against every lane's
state at that moment and then advances its own lane, which is exactly what an
accepted state write does in serving. Every trial is scored by the serving
verifier's reconstruction delta.

Graded quantities: `coverage_at_zero_fa`, the recognition kept at the
calibrated operating point (a bounded false-accept budget over measured wrong
trials, with the threshold shipping beside the checkpoint as the calibration
serving loads, so the judge and its bar freeze together); rank-1
identification over the full enrolled roster; the collision rate, spans two or
more baselines explain, which is the arbiter's flag case; and the new-speaker
rate, never-enrolled identities no baseline may explain. `reconstruction_eer`
and cosine over identical trials are diagnostic columns and grade nothing.

**Protocol evolution, and the measurement that forced it.** The first graded
protocol paired cold single clips, whole-clip against whole-clip, over 20,000
trials and 159 held-out identities. It measured two things at once. The
mechanism works in the mean, since impostor conditioning reconstructs held-out
spans roughly three times worse than the speaker's own. And cold-versus-cold
is the maximum-variance pairing, whose per-trial overlap left the delta at
28.7% EER against 16.5% for cosine on identical trials. That is a trial the
product never runs, so the protocol was replaced by the live-lane trial above,
and bars are derived under the trial shape serving executes.

**Against the field.** Vox1-O cleaned trial list (`veri_test2.txt`),
zero-shot, since the model has never seen a VoxCeleb speaker. Both scorings
run over identical trials, with the generative delta as the headline and
cosine as the comparable row. Published bars for context (retrieved
2026-08-04): ECAPA-TDNN 0.80–0.90%, TitaNet-L 0.66%, CAM++ 0.71%,
ReDimNet-B6+AS-Norm 0.37%, WavLM-Large fine-tuned 0.38%. Commercial
speaker-ID APIs publish nothing, so any credible public number is the first
rung. The best of three zero-shot gradings on this list is reconstruction
EER 32.65% and cosine EER 30.85% over 37,611 trials, a starting point
reported for calibration of the reader.

**The internal control.** The profile head has also been graded head-to-head
against a strong production embedding baseline, WeSpeaker's ResNet34, on the
product's internal trial shape: trials drawn from held-out identities of the
training corpora, both systems scoring identical trials by cosine. At the
first grading the profile scored 8.30% EER against the baseline's 10.35% over
20,000 trials across 100 held-out identities. On a later trial set of 20,000
trials, half target and half impostor, drawn from 8,600 clips across 159
held-out identities, the profile scored 13.73% against the baseline's
14.23%. The comparison is scoped to the internal trial shape: the baseline's
published Vox1-O rows sit in the production tier above, and on the internal
shape the same model degrades to 10–14% EER, where the architecture's own
profile already edges it. Later training runs traded profile-space geometry
for other objectives and the head-to-head re-graded in the baseline's favor;
every run's gate re-measures it on identical trials.

**The false-accept ladder.** The product claim is *recognition without
confusion*, which is a statement about false accepts. The reported row is
true-accept rate with false accepts held at 0, 1e-4, 1e-3, and 1e-2, plus
minDCF at p_target 0.01 and 0.001. The gate that matters: whether *anyone at
all* can be committed to at the bounded operating point across the full public
trial set.

**Routing, on its own terms.** Multi-call scenarios driven through the serving
session with holds legal: accuracy over **committed** segments (target
approximately 1.0), deferred rate as the price of precision, and merged rate,
meaning voices sharing a lane at stream end. Diarization error rate measures a
different property, and the quantity graded here is accuracy over committed
attributions.

**Speech presence.** AVA-Speech frame-level AUROC against Silero (0.819) and
MarbleNet (0.858).

**Long-horizon stability.** A pre-traffic probe streams 120 identical
one-second chunks over a real session and requires every output to settle
inside bounds. It exists because per-clip accuracy cannot see a serving state
that slowly walks away from the signal, and it has already refused a candidate
that passed every offline check.

**State prediction through the persistence boundary.** The `state_prediction`
probe grades the state object itself: whether a persisted state, carried
through the bytes boundary, continues the same trajectory, and whether the
state space separates speakers. Protocol: 100 speakers (VoxCeleb2, manifest
`speaker_cuts.json`), 60 s cuts; snapshot the recurrent speaker state at
frame 25 (2.0 s) and frame 62 (4.96 s on the 80 ms grid); carry the 2 s
snapshot through the bytes persistence boundary, evolve it through the real
2 to 5 s audio, and compare against the uninterrupted 5 s state. The
within-speaker prediction distance is exactly 0 on all 100 speakers across
all four state views (recurrent caches, speaker profile, span fold, final
frame): the restored state, evolved, lands exactly on the uninterrupted
state. The across-speaker L2 mean is 180.98 (p05 142.83) on the recurrent
state, against a within-speaker distance of exactly 0. The claim boundary is
precise: this confirms the fold is exact and the state space separates
speakers. It does not measure cross-utterance same-speaker proximity, which
is what `reconstruction_eer` measures. Artifact: `state_prediction.json`
under the run's prefix.

### 6.3 The two-call test

The two-call persistence test of §1.2 as a runnable protocol. Call 1 (A+X)
diarizes from scratch and both voices enroll from their own committed lanes.
Call 2 (A+Y) preloads A's stored identity: A must resolve as *returning A*, Y
must mint a new lane, and no segment may ever land in another voice's lane.
Grading is exact and binary per obligation, over committed segments only:
**returning recognized**, **new minted**, **zero misattribution**. One wrong
assignment fails the run outright. Holds are allowed, since an abstained
segment is deferred and deferral is a legal outcome. Time-to-recognition
(median and p90) grades the t₂ bet of §4.5.

The protocol runs at three depths.

1. **The jarvis probe** runs it inside the eval job on shipped conversation
   segments: the canonical two-voice interview, cut into sub-clips, scored
   under the run's own reconstruction decoder, with the verdict in
   `jarvis_probe.json`.
2. **The identity eval** exercises the same obligations over the enrolled
   roster in `identity_verification.json`.
3. **The live probe** runs it on the production stack: two consecutive calls
   on the same socket the LiveKit worker speaks, where recognition across the
   hangup is the verdict and a "who are you" event on the returning voice is
   the failure.

The live probe is the release-relevant read. Claim 1 holds for the product
when a returning voice is recognized on the production path.

At scale, the same obligations measure cross-call identity error, lane
fragmentation, false assimilation, and time-to-lock across different
interlocutors, gaps of weeks to months, device and room changes, and short
utterances. Identity retention under longitudinal drift (VoxAging-style spans)
is graded against false-assimilation rate. The corruption protocol covers
adversarial insertion, overlap, clipping, and wrong routing, measuring state
corruption rate, downstream error amplification, and rollback recovery through
the transition log.

### 6.4 Memory salience

Longitudinal conversations with human annotations at multiple levels: factual
durability, emotional and interpersonal significance, surprise relative to the
speaker's baseline, and later usefulness to an assistant. The comparison runs
transcript-only LLM importance, raw ‖δ‖, the Mahalanobis-normalized delta of
§5.4, and fused retrieval, on Recall@k, NDCG, and pairwise preference. The
thesis is supported only if the identity-conditioned innovation adds
calibrated retrieval value *after* controlling for transcript semantics.

### 6.5 Runtime

Replay asynchronous streams with controlled history lengths while holding
active updates constant: recurrent latency and memory must stay flat as T
grows while a cached-attention baseline accumulates state. Sweep B for the
occupancy threshold where splicing becomes throughput-efficient. Report
encoder and registry costs separately from the inner recurrent kernel, so a
fast state step is not mistaken for end-to-end latency.

### 6.6 Claim coverage

| Claim | Kind | What grades it |
| --- | --- | --- |
| **1.** Continuous speech resolves to extension, birth, or hold, exhaustively | Conditional theorem | Disjoint reachable supports (Appendix B); the collision rate measures the distance to the precondition |
| **1, core.** The fold identity \(h_c = h_a + \Sigma\delta_j\): the state is the accumulation and the log is the object of record | Falsifiable thesis | The three observations of §8.1; the clone invariant graded by `reconstruction_eer`, `recon_separation_rel`, the jarvis probe |
| \(h^*\) is the judge and \(h_0\) is the origin record | Design ruling with a measurable consequence | Identity retention under drift without increased false assimilation (§6.3) |
| Recognition is decisive or held by t₂ | Empirical claim | Time-to-recognition and early-call accuracy (§6.3) |
| The largest normalized deltas are the most significant memories | Falsifiable hypothesis | §6.4, against transcript-only baselines |
| **2.** Each lane has constant-size online state | Architectural guarantee | \(d\) fixed by construction; registry and archive may grow |
| **2.** Recurrent stepping is independent of elapsed history | Architectural guarantee | The runtime protocol (§6.5): flat latency and memory as T grows |
| **2.** Cross-session persistence of the recurrent state | Systems claim | The two-call test (§6.3), ending on the live production probe |
| **2.** Reconstruction-delta scoring as the verification rule | Novel mechanism | The product protocol, the Vox1-O rows, and the internal control of §6.2 |
| **2.** Routing and state-write authority as separate decisions, quarantine plus retroactive resolution | Novel as stated policy | Committed accuracy approximately 1.0 on free-running replay (§6.2) |
| Per-speaker models adapted online, claiming audio by likelihood | Established prior art | Soldi et al. measured adaptation beating static models (§7.1) |
| This composition is novel | Prior-art question | Judge against §7, including the concurrent ARR submission |

## 7. Related work

The nearest popular class is embedding-and-clustering diarization: extract
x-vectors, cluster them, tune a similarity threshold. The lineage this work
belongs to is older: **a model per speaker, adapted online, that claims audio
by explaining it**, plus the streaming-state and agent-memory lines surveyed
here.

### 7.1 Per-speaker adaptive models

- **E-HMM / evolutive HMM indexing** (Meignier et al., *Computer Speech &
  Language* 20(2–3), 2006; [PDF](https://hal.science/hal-01318554/document)).
  Each HMM state *is* a speaker; models are re-estimated from current
  assignments and the loop repeats until the candidate speaker is validated or
  rejected.
- **VBx** (Diez, Burget, Matějka, *Odyssey* 2018, Bayesian HMM with
  eigenvoice priors;
  [PDF](https://www.isca-archive.org/odyssey_2018/diez18_odyssey.pdf); the
  x-vector form is Landini et al., *Computer Speech & Language* 71, 2022).
  An ergodic Bayesian HMM whose states are speakers.
- **Incremental MAP adaptation** (Soldi et al., *Odyssey* 2016, DOI
  `10.21437/Odyssey.2016-55`). Semi-supervised: per-speaker GMMs seeded from
  a brief labeled phase with the speaker count known, then online attribution
  to the highest-likelihood model, then updating that model. The measured
  result that matters: adapting during the call beat holding the model static,
  **18.7% versus 22.4% DER averaged over the RT sets** at 3 s latency.
- **UIS-RNN** (Zhang et al., ICASSP 2019;
  [arXiv:1810.04719](https://arxiv.org/abs/1810.04719)). Every speaker gets an
  instance of a parameter-sharing RNN whose recurrent state persists across
  that speaker's segments: the essential inner-lane idea, within one session.

What none of these do is *keep* the speaker model. It is an instrument for one
recording, discarded when the recording ends.

### 7.2 Streaming and persistent speaker state

- **LS-EEND** ([arXiv:2410.06670](https://arxiv.org/abs/2410.06670)) updates
  online attractors at linear temporal complexity.
- **Streaming Sortformer**
  ([arXiv:2507.18446](https://arxiv.org/abs/2507.18446)) keeps an
  arrival-order speaker cache of observed embeddings.
- **Unmixing the Crowd**
  ([arXiv:2604.03219](https://arxiv.org/abs/2604.03219)) reports long-form
  re-identification within a conversation from a lightweight online memory of
  per-identity centroids. **EvoTSE**
  ([arXiv:2604.06810](https://arxiv.org/abs/2604.06810)) evolves target
  enrollment from reliability-filtered estimates. **G-STAR**
  ([arXiv:2603.10468](https://arxiv.org/abs/2603.10468)) couples
  cache-conditioned global tracking to attributed transcription.
- **FDE-Mamba** (*Appl. Sci.* 16(10):4688, 2026; DOI
  [`10.3390/app16104688`](https://doi.org/10.3390/app16104688)) is the
  architectural cousin: a causal selective SSM whose personalization module
  runs its state update over speaker-conditioned features, the target speaker
  injected by FiLM modulation, deciding frame-wise whether the target is
  speaking. The
  speaker enters as a static enrollment embedding from a separate
  verification model, and the SSM state is an instrument for one utterance.
  Here the recurrent state *is* the speaker, and speech presence is one of
  its readouts.

These come increasingly close to persistent acoustic identity. The state in
each is optimized for tracking, extraction, attribution, or detection, and
none exposes it as an identity-indexed episodic memory substrate.

### 7.3 Generative attribution

GMM-UBM verification accepts a claimed identity by likelihood ratio against a
background model (Reynolds et al., *DSP* 10, 2000). Its known weakness is that
raw likelihood answers to content, channel, and style as much as to speaker,
and the classical control is cohort score normalization. Speaker-specific
generative scoring has re-emerged for deepfake detection: **PVP**
([arXiv:2605.17737](https://arxiv.org/abs/2605.17737)) fits a GMM per phoneme
per protected speaker over aligned self-supervised embeddings, estimated from
bona fide reference speech, and scores test audio by likelihood under that
profile; the phoneme alignment is a content control, judging each realization
against the speaker's own distribution for that phoneme. The profile is a
static enrollment-time estimate: it does not accumulate across encounters,
and the judgment is likelihood under a fixed model. Reconstruction
conditioned on a speaker representation exists as a *training* objective whose
decoder is discarded at test time (Cho et al., *Interspeech* 2020;
[arXiv:2010.11221](https://arxiv.org/abs/2010.11221)). We found no prior work
that deploys the reconstruction comparison itself as the verification rule.

### 7.4 Evidence-gated memory

- **Online TS-VAD** (Wang, Li, Lin, *Interspeech* 2022) admits a frame to its
  target-speaker buffer only above a fixed existence probability, explicitly
  "for higher purity."
- **EvoTSE** admits a new estimate to enrollment memory only above a
  reliability threshold.

Evidence-gated adaptation is prior art. This work states the gate as a
separation of powers, with deferral as a first-class outcome that is resolved
retroactively.

### 7.5 Speaker-linked agent memory and longitudinal drift

**AFA** ([arXiv:2604.25022](https://arxiv.org/abs/2604.25022)) routes
recognized speakers to separate per-user memory stores to prevent persona
confusion, using identity as an upstream *key*. Here the speaker
representation itself is recurrent and longitudinal, and its accepted
transitions become part of the memory record. Agent-memory systems retrieve
text from external stores: by recency, relevance, and importance scoring in
Generative Agents ([arXiv:2304.03442](https://arxiv.org/abs/2304.03442)), and
by LLM-directed paging between main and archival context in MemGPT
([arXiv:2310.08560](https://arxiv.org/abs/2310.08560)). The acoustic
innovation supplies a second, speaker-relative importance signal at write
time. Closest in substrate is **PRECOG/SMC**
([arXiv:2608.02560](https://arxiv.org/abs/2608.02560)), which pre-computes a
language model's SSM hidden states offline and injects them as initial
conditions for retrieval and persistent device memory, relying on the same
time-translation invariance the fold identity rests on. Its states summarize
text rather than a person, accumulate by weighted averaging rather than gated
writes, and carry no identity index. The cognitive
literature supplies an older bridge: spoken-word recognition improves when a
repeated item is heard in the same voice, and detailed voice information is
retained in long-term episodic traces (Palmeri, Goldinger, Pisoni 1993;
Nygaard & Pisoni 1998). That evidence undermines the assumption that lexical
meaning and talker-specific acoustic detail should be separated before memory
formation.

Longitudinal voice change is why a static identity point is insufficient. Age
mismatch degrades verification (Singh et al., *Interspeech* 2023;
[arXiv:2306.07501](https://arxiv.org/abs/2306.07501)), pathology moves
embeddings while retaining same-speaker structure (Thienpondt et al.,
*Interspeech* 2023; [arXiv:2307.04744](https://arxiv.org/abs/2307.04744)),
and VoxAging
([arXiv:2505.21445](https://arxiv.org/abs/2505.21445)) and VoxKnesset
([arXiv:2603.01270](https://arxiv.org/abs/2603.01270)) show drift over years.
Most verification work treats drift as nuisance to remove. Here the invariant
component supports identity while the accepted residual is retained as memory.

A concurrent anonymous ACL Rolling Review submission, "From Voiceprints to
User Entities: Online Speaker-Memory Construction for Multi-User Spoken
Agents" (OpenReview 0ZziGgJa2E), appeared during drafting. Novelty claims
should be judged against its full contents when available.

## 8. Limitations and falsifiers

### 8.1 What would falsify claim 1

Three observations kill claim 1, in ascending order of damage.

1. **A persisted interval that fails to reproduce by folding.** For a stored
   lane, \(h_a + \sum_{a<j\le c}\delta_j\) over the log segment diverges from
   the persisted \(h_c\) beyond float rounding. The log is then a record
   beside the state, and the state is something other than the accumulation of
   the increments.
2. **A checkpoint that is not derivable from the log.** A persisted state that
   no prefix sum produces. Checkpoints are then primary storage and the
   increments are decoration.
3. **A lane whose tip decodes to a different voice than its origin lineage.**
   The fold moved off the speaker while the write gate accepted every step,
   breaking the clone invariant along a single accepted trajectory. This is the
   failure the evaluation is built to catch first.

### 8.2 What would falsify claim 2 and the sub-hypotheses

- The generative delta fails to beat its own cosine row on Vox1-O. The decoder
  is then carrying no speaker information the embedding lacks, and the native
  scorer is decoration.
- No speaker can be committed to at the bounded-false-accept operating point
  on the public trial set at any useful true-accept rate. The write gate's
  premise, that precision is reachable when recall is allowed to wait, fails
  its measurement.
- Committed accuracy in the two-call test stays below approximately 1.0 while
  the deferred rate is already high. Deferral is supposed to buy precision, and
  if it does not, the hold is latency without payoff.
- Baselines drift under adaptation such that a returning speaker's resumed
  state performs worse than a cold start. That attacks persistence itself, the
  part with the least prior art behind it.
- The identity-conditioned innovation adds no retrieval value over
  transcript-only importance (§6.4). Deltas are then provenance, and the
  delta-indexed-memory half of the thesis falls.
- Latency or memory grows with history length T at fixed active updates B
  (§6.5). The systems claim is then marketing.

### 8.3 Deployed mechanisms that lag the stated design

Three mechanisms in the running system are narrower than the design this paper
states. Each is recorded here so no measured number is read as evidence for
the fuller mechanism.

- **The decision rule.** Section 4.5 and Appendix A state a per-lane running
  log-evidence sum with bars derived from the wrong-write budget. The deployed
  rule is a one-shot calibrated delta against a single threshold per span,
  with the held pool and its retroactive drain standing in for accumulation
  across spans. Wald optimality is a property of the stated rule, and it is
  not a property of the deployed approximation.
- **The cross-call comparator.** Section 3.4 makes the lineage tip \(h^*\) the
  judge. Within a call, that is what runs. Across calls, the roster key that
  admits a returning person is the voiceprint stored at first enrollment, and
  the recurrent lineage is loaded after recognition. The evaluation store
  already implements the corrected semantics by persisting the evolved lane
  after every call, so evaluation and production currently disagree, and
  evaluation is the corrected one.
- **Snapshot versioning for replay.** Section 5.4 describes a memory event
  whose \(\rho_k\) dereferences to the state at that moment. Persisted state
  is currently one object per person, overwritten by the latest fold, so a
  moment older than the person's last call resolves to the current state
  instead of the state that existed when the moment was stamped. Exact replay
  is a property of the fold identity and it awaits per-revision storage in the
  product.

### 8.4 A measured limitation of the voice-prompt readout

The clone invariant's generative evidence currently rests on the
reconstruction-decoder grading alone, because the one measured alternative
readout fails. The `identity_latch` probe primes PersonaPlex generation
(10 s, temperature 0.4, seed 0) with voice-prompt embedding snapshots
captured at 0.5, 1, 2, 4, 8, 16, 32, and 60 s of the caller's audio, then
scores each generation by TitaNet-L cosine against the source speaker's
held-out clip (retention) and against a 500-speaker cohort (floor), over the
same 100-speaker VoxCeleb2 data plane and the same checkpoint as the
state-prediction probe of §6.2. If the accumulated state read out as a
voice, retention would climb past the floor as the snapshot window grows.
It does not. Writing T* for the snapshot length at which retention clears
the cohort floor, T* is null: retention climbs 0.01 to 0.18 across the
snapshot ladder and stalls against a flat cohort floor of roughly 0.30, the
margin stays negative at every snapshot (at 60 s: margin median −0.118,
Wilcoxon p = 2.2e-12), and 18 of 100 speakers sit above the cohort max.

The controls exonerate the harness. Under the identical harness and a
byte-identical data plane (`identity_latch_controls.json`): a
real-versus-real scorer sanity row reads 0.668 against a 0.386 floor
(p = 7.45e-16), the shipped production voice prompt (NATF3) clones
same-voice at 0.867, and snapshot capture and replay fidelity is exactly
1.000. The scorer, the loop, and the snapshot path all perform. What fails
is the readout: priming the speech loop from accumulated voice-prompt
snapshots does not latch the generated voice to the caller, while the same
loop with a constructed voice prompt clones at 0.867. The generative claim
therefore stands on the reconstruction-decoder grading (`reconstruction_eer`,
`recon_separation_rel`, and the jarvis probe), and §6.1 marks the clone
invariant accordingly.

### 8.5 Failure modes the design keeps in view

**Nuisance entanglement.** A new microphone must not become the most important
memory. The write gate refuses dirty spans, and salience is scored against the
speaker's own transition geometry.

**Overlap.** A mixed chunk is never forced into a single persistent state.

**Catastrophic assimilation.** A current state can become self-confirming, so
commits are slow, snapshots are kept, and holds are legal indefinitely.

**Cloning.** If a synthetic clone reproduces every feature available to the
router, no acoustic rule recovers the physical source (Appendix D). Persistent
acoustic identity is personalization, and it is never the sole authentication
boundary.

**Biometric privacy.** A persistent voice profile is biometric and relational
data. It requires explicit enrollment, encryption, scoped access, and deletion
that removes state, anchors, deltas, transcript bindings, and derived indexes.
A system that remembers without consent is not an acceptable endpoint of this
architecture.

## Appendix A: Sequential decision theory and recognition time

Evidence, for an ordered audio observation X with instantaneous readout p_X,
against lane s:

```text
e(X, s) = err(X | clone(h*_s)) − err(X | p_X)
```

Content, channel, and difficulty are properties of the span, so they cancel in
the difference. Section 4.2 gives the deployed form, whose normalizer is a
zero-state lane. The test is per lane and absolute, with no cross-lane
comparison and no argmax.

The settled decision rule is sequential, Wald's SPRT. Each lane keeps a running
log-evidence sum over the spans it is offered. The sum crossing the upper bar
commits, crossing the lower bar rejects, and in between the lane accumulates.
No decision is a legal state, indefinitely.

The bars are derived. The upper bar is log((1−β)/α) with **α the product's
wrong-write budget**, so the zero-corruption invariant is the input parameter
of the test. N lanes testing at α compound to roughly Nα, so **the per-lane bar
is derived stricter than the aggregate promise**. By Wald-Wolfowitz optimality,
no rule reaches the same error rates on less evidence, which makes
waiting-until-sure also the fastest safe policy.

Recognition time is a first-passage of the uniqueness condition:

```text
t_rec = min { t : ∃! s, Λ_s(t) ≥ log((1−β)/α) ∧ ∀ s' ≠ s, Λ_{s'}(t) ≤ log(β/(1−α)) }
```

Section 8.3 records that the deployed rule is a per-span calibrated threshold,
so this appendix states the target rule and its derivation.

## Appendix B: Conditional lane identifiability

Define R(h) as the support of observations that are valid continuations of the
corresponding trajectory. If the reachable supports of all active lanes are
pairwise disjoint, an incoming observation is compatible with at most one lane,
because an observation compatible with two lanes would lie in their
intersection.

This is a **conditional theorem**. The research question is how closely learned
reachable sets approach separation under channel variation, phonetic content,
illness, aging, mimicry, and overlap. The collision rate of §6.2 measures the
distance to the precondition. The induction that carries one voice per lane
across the whole trajectory is the write gate of §4.4: every accepted revision
is certified against the lane's own tip before it folds, so a lane that starts
pure stays pure.

## Appendix C: Corruption, rollback, and holds

A bad update turns future correct observations into apparent impostors and
future impostors into apparent continuations. Corruption is self-reinforcing,
which is why it belongs to the identity theory itself.

The required machinery: abstention; quarantine of uncertain audio; delayed
persistent commits; rollback to the last trusted snapshot through the
transition log; and **hold-and-resolve** when two explanations remain
plausible, where the audio is held, folded into no lane, and resolved later by
evidence, with the resolution applied back onto the timeline. Lanes are
immutable once committed, with no merges, no reindexing, and no reassignment.
Ambiguity is absorbed as latency in the held pool, and the established lineage
stands.

## Appendix D: The boundary of acoustic identity

If a synthetic clone reproduces every feature available to the router, then
p(x | human S) = p(x | clone of S), and no acoustic rule recovers the physical
source. The lane theorem concerns continuity of an acoustic trajectory, while
legal identity and authorization live elsewhere. Speaker state is never the
sole security boundary.

A dynamical model does get one testable edge over a static verifier. It can ask
whether audio is a plausible *next* realization given the current state, so
replaying an old clone may be identity-similar while temporally implausible.
That is an advantage to measure, and §6 grades it.
