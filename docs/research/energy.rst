``energy.py`` research notes
==============================

Background for ``sili/energy.py``'s homeostatic energy dynamics. This
document holds the investigation narrative, measured numbers, and
design-tradeoff reasoning that used to live inline in the module's
docstrings; the source file keeps concise functional docs (parameter
types, brief purpose) and points here for the "why." See ``PROOFS.md``
for the full mathematical treatment and ``CITATIONS.md`` (repo root)
for external work referenced by name below.

``h`` is kept in the autograd graph throughout via straight-through
gating:

- Normal kept neurons: ``h * gate`` -- gradient flows through normally.
- Fired neurons: constant ``2.0`` -- no gradient through ``h_out`` on
  this path; ``aux_loss`` reaches ``h`` directly via
  ``new_energy_t = c - gamma*h`` (see ``aux_loss.zero_init_escape``
  below).
- Shutoff neurons: constant ``(e+2)`` -- same as fired, ``aux_loss``
  path active.
- Suppressed neurons: zero -- no gradient.

``energy`` is plain numpy -- running state, not a learned parameter.
The caller owns batch iteration; this module does not accept batched
tensors.

.. _apply_energy_dynamics.precision_vs_reactivity:

``precision`` (population loop) vs. ``reactivity`` (per-neuron loop)
-----------------------------------------------------------------------

*ID:* ``apply_energy_dynamics.precision_vs_reactivity``

``precision`` (lambda_kl) is a population-level control loop: it pushes
the ACHIEVED active fraction (rho, a population statistic) toward
``density`` (beta) via a KL term with no gradient to ``h`` (the mask is
discrete) -- a "how many are active" loop, blind to which specific
neurons.

``reactivity`` (alpha) is a per-neuron control loop: it pushes each
neuron's own ``new_energy_t`` toward ``setpoint`` (tau) via a quadratic
loss WITH a gradient to ``h`` (the linear surrogate) -- a "how
comfortable is this specific neuron" loop.

Both land in the same ``aux_loss`` scalar but are not the same
mechanism and don't substitute for each other.

.. _apply_energy_dynamics.p_vs_density:

``p`` (hard ceiling) vs. ``density`` (target) -- why they must stay far apart
--------------------------------------------------------------------------------

*ID:* ``apply_energy_dynamics.p_vs_density``

``p`` is a HARD CEILING on active neuron fraction -- a hardware/
telemetry-driven compute-limit ceiling (thermal, battery, update-rate),
NOT a tuning knob for learning quality and NOT the thing that should
shape learned sparsity. Never exceeded under any condition, including
fire events and pain signals. Exceeding ``p`` risks GPU thermal
runaway, battery overdraw, and update-rate collapse (30-60hz ->
2-5hz) that causes physical instability in motor-control regions. Set
jointly by PFC (cognitive load target), GPU/CPU temperature monitors
(thermal throttle), and battery level + distance to charger (power
reserve).

``density`` is the target activation density / sparsity setpoint
(beta) -- the actual LEARNED sparsity should usually land below ``p``
on its own, driven down by ``precision`` (plus shutoff/forced-firing)
competing against whatever task objective is training the network.

``p`` MUST sit clearly above ``density`` (roughly 5-10x, e.g.
``p=0.05`` with ``density=0.01``) so KL/shutoff/forced-firing -- not
the hard ceiling -- are what the network actually has to satisfy while
also chasing its task objective. This relationship was previously
(silently) invertible; ``EnergyDynamics.__init__``'s
``density <= p * 0.8`` assertion exists specifically to catch that, not
just document it.

.. _apply_energy_dynamics.fire_reset_to_zero:

``fire_reset_to_zero``: a hard reset beats a small refractory drain
------------------------------------------------------------------------

*ID:* ``apply_energy_dynamics.fire_reset_to_zero``

Opt-in, default False (preserves existing behavior exactly). When
True, a fire event sets ``e <- 0.0`` instead of the default
``e <- e - 2*gamma`` refractory drain.

The default drain is tiny relative to ``drive`` whenever the opposing
continuous term (``gamma*|h|``) is small (e.g. a cold, near-zero-init
population) -- the population can climb back to threshold and re-fire
within a handful of steps, degenerating from "rare recovery event"
into near-continuous forced-firing that saturates the downstream
output to a near-constant value regardless of real input. Firing is a
discrete, metabolically distinct event from normal continuous
operation (biologically: an action potential), so a hard reset is a
more direct model than a small linear drain.

Does NOT weaken Theorem 6(a) (Omega = {|e|<=2} positively invariant,
``energy-proofs.md``) -- that proof only requires the post-fire update
to strictly reduce ``|e|``, which ``e<-0`` satisfies unconditionally.
Mutually exclusive with ``fire_cost``.

.. _apply_energy_dynamics.fire_wake_gradient:

``fire_wake_gradient``: a guaranteed-magnitude gradient, not a soft pressure
--------------------------------------------------------------------------------

*ID:* ``apply_energy_dynamics.fire_wake_gradient``

Adds ``fire_wake_gradient * wake_sign * h`` at KEPT-FIRED positions
only. Its gradient is exactly ``fire_wake_gradient * wake_sign`` there
regardless of ``h``'s value -- a hard, deterministic magnitude, unlike
``energy_loss``'s gradient (which depends on
``new_energy_t - setpoint``). Deliberately separate from
``energy_loss``: ``(h * wake_gate).sum()`` backprops exactly
``wake_gate`` into ``h`` regardless of ``h``'s actual value.

Caller must size this to clear whatever downstream quantization floor
applies -- this module has no visibility into layer-specific scale, so
tune empirically against a direct before/after weight measurement, not
by derivation.

``wake_sign`` is a required, precomputed +-1 array, same length as
``h.ravel()``, fixed per position so fired neurons don't all get
pushed the same direction every time. ``EnergyDynamics.forward``
derives this once from a fixed seed (``wake_seed``) and reuses it;
direct callers of ``_apply_energy_dynamics`` must supply their own.

Default 1e-2 in ``EnergyDynamics`` (``WAKE_GRADIENT``); the function's default stays None. A fired neuron outputs a constant, so without this, firing changes the output but teaches
the neuron's weights nothing. Measured in sili_quartz's toy autoencoder, behind SiLU
(`capacity, section 4 <https://github.com/SimLeek/sili_quartz/blob/research/energy-controller/docs/results/2026-12-08-capacity.md>`_):

- at a 30x learning rate it made full energy the most stable arm (fvu 0.224, sd 0.010, against
  0.513, sd 0.269 without);

- at the normal rate it was within +-0.002;

- 1e-3 was worse than either.

Behind a ReLU it cannot help: a dead ReLU passes no gradient back to its weights.

.. _apply_energy_dynamics.rng_seeding_bug:

Real bug: the exploration noise draw had no seeding path at all
----------------------------------------------------------------------

*ID:* ``apply_energy_dynamics.rng_seeding_bug``

The ``rng`` parameter is opt-in (default None, preserves exact
existing behavior: draws from bare global numpy RNG state). Before it
existed, the exploration noise draw had no way to be seeded at all --
confirmed directly this makes energy-enabled runs genuinely
non-reproducible run-to-run even with an otherwise identical config
(task RNG, FP4 rounding RNG, and everything else seeded), since
whatever consumed global numpy state earlier in the process shifts
this draw. Pass a seeded ``np.random.Generator`` (matching
``DISLDOLayer``'s own ``rng=`` convention) for reproducible
comparisons.

.. code-block:: python

   # as of PR (energy.py, this docs pass):
   noise_src = rng if rng is not None else np.random
   noise = noise_src.normal(0.0, exploration, size=(n,)).astype(dtype)

.. _apply_energy_dynamics.wake_gate_steps:

``wake_gate_steps``: the whole mechanism must be gated, not just drive
-----------------------------------------------------------------------

*ID:* ``apply_energy_dynamics.wake_gate_steps``

Opt-in, default None (preserves exact existing behavior). Gates the
WHOLE per-neuron mechanism, not just ``drive``. Neurons whose
``steps_since_fired`` has reached or passed this many calls without
firing ("stale") get the full computation -- drive, noise, drain,
fire/shutoff eligibility, the top-p competition, and ``energy_loss``'s
gradient pressure -- exactly as if ``wake_gate_steps`` were None.
Neurons that HAVE fired within the last ``wake_gate_steps`` calls
("awake") are excluded from ALL of that entirely: their energy stays
frozen at its input value, they never enter fire/shutoff or the top-p
competition, they contribute nothing to ``energy_loss``, and
``h_out=h`` for them exactly -- as if they were never passed through
``EnergyDynamics`` this call.

Distinct from the population-level ``p``/``density`` knobs (which
shape the aggregate active fraction, not which specific neurons) and
from ``fire_wake_gradient`` (a one-off gradient at fire time, not an
ongoing state change). Proposed to address the classic dead-neuron
problem generally (not just zero-init specifically): a neuron that
hasn't fired in a long time keeps getting pushed toward threshold,
while a recently-active one is left alone entirely to settle.

**Two earlier, narrower versions were tried and rejected**: (1) a
multiplicative BOOST on drive for stale neurons (``drive * multiplier
> 1``), and (2) masking ONLY drive to 0 for awake neurons while
leaving noise, drain, thresholds, and ``energy_loss``'s gradient
pressure active for them. BOTH confirmed directly to cause the same
sustained-divergence failure (grad_norm climbing to NaN by roughly
step 1600) at every tested gate value -- masking drive alone isn't
enough; the ENTIRE mechanism must be gated. Do not reintroduce either
narrower version without re-verifying stability.

.. code-block:: python

   # as of PR (energy.py, this docs pass) -- the gate computation:
   stale = (ssf_flat >= wake_gate_steps) if wake_gate_steps is not None else np.ones(n, dtype=bool)
   new_energy = energy_flat + drive + noise - activation_cost * np.abs(h_dz)
   # ... fire/shutoff resolved only within `stale` ...
   new_energy = np.where(stale, new_energy, energy_flat)  # awake: energy frozen
   # WRONG (the two rejected versions): scaling/masking drive alone, e.g.
   #   awake_drive_scale = 0.0 if not stale else 1.0
   #   new_energy = energy_flat + drive * awake_drive_scale + noise - activation_cost * np.abs(h_dz)
   # -- still leaves noise/drain/thresholds/energy_loss active for "awake"
   # neurons, reproducing the same NaN-by-step-1600 divergence.

.. _apply_energy_dynamics.stagger_wake_init:

``stagger_wake_init``: avoiding simultaneous first-eligibility
---------------------------------------------------------------

*ID:* ``apply_energy_dynamics.stagger_wake_init``

Opt-in, default False. Only meaningful with ``wake_gate_steps`` set.
``steps_since_fired`` resets to all-zeros on every shape change (see
``EnergyDynamics.forward``) -- with nothing having fired yet (e.g.
all-zero-init), every neuron reaches "stale" on the exact same step
(``step == wake_gate_steps``), so the whole population becomes
fire-eligible simultaneously instead of the intended staggered
wake-up. When True, initializes ``steps_since_fired`` to a uniform
random draw over ``[0, wake_gate_steps)`` instead, spreading first
eligibility across the first ``wake_gate_steps`` calls. Uses ``rng``
if given, else ``RandomState(wake_seed)`` -- same convention as
``wake_sign``'s own seeded draw.

.. _apply_energy_dynamics.decay_mean_reversion:

``decay``: mean-reversion, fixing the random-walk-drift bug
---------------------------------------------------------------

*ID:* ``apply_energy_dynamics.decay_mean_reversion``

Opt-in, default 0.0 (exact no-op, bit-identical to prior behavior).
Found empirically in the sili_peridot dense-vs-sparse MQAR investigation:
a "neutral" calibration (``drive == activation_cost * E[|h|]``) only
zeroes the EXPECTED per-step drift -- it does not make energy sit near
0. With no restoring force, ``new_energy = energy + drive + noise -
activation_cost*|h|`` is a driftless random walk bounded only by the
+-2.0 clamps, which spreads out and gets absorbed at a boundary by
chance, not because a neuron is actually behaving pathologically.
Confirmed via direct simulation (2000 neurons, healthy i.i.d. |h| at a
neutral calibration, no training pathology involved at all): the final
energy histogram came out FLAT across the whole [-2,2] range (only
~11% within [-0.2,0.2] -- exactly what a uniform distribution gives,
i.e. zero real concentration near 0), and the resulting shutoff/fire
event ratio was ~8x asymmetric purely from |h|'s right-skewed cost
(an occasional large |h| spike costs far more than a typical quiet
step gains) -- reproducing the real training run's measured 7.6-20%
standing shutoff population vs a 0.02-0.03% fire trickle almost
exactly.

``decay`` adds a discrete OU-style relaxation term:

.. code-block:: python

   new_energy = energy * (1.0 - decay) + drive + noise - activation_cost * np.abs(h_dz)

preserving "gain from quiet, lose from active" exactly (those terms
are unchanged) while pulling a TYPICAL neuron back toward 0 instead of
letting it randomly drift to a clamp. A neuron with a SUSTAINED bias
(chronically quiet/dead, or chronically loud/saturated) still
overcomes the pull and reaches fire/shutoff -- the escape guarantee
this class exists for is preserved.

**Required relationship between decay and drive**: a permanently-quiet
neuron's (``|h|=0`` always, the literal zero-init/dead-neuron case)
deterministic fixed point (ignoring noise) is ``E* = drive / decay``.
For it to ever reach the fire threshold, the fixed point itself must
clear it: ``drive / decay > 2.0``, i.e. ``drive > 2.0 * decay``. Below
that, decay's pull permanently outweighs drive and a genuinely dead
neuron can never escape. ``EnergyDynamics.__init__`` asserts this
whenever ``decay > 0``.

**Approximate per-step boundary-crossing rate** (order-of-magnitude
only -- treats in-bounds dynamics as a linear AR(1) process, ignores
the absorbing-boundary correction, assumes a symmetric Gaussian
stationary distribution vs real |h|'s right skew): at a neutral
calibration, ``Var(E) ~= (activation_cost**2 * Var(|h|) +
exploration**2) / (2*decay)`` for small decay, and the per-step
probability of crossing either boundary is approximately
``2 * (1 - Phi(2.0 / sqrt(Var(E))))``. Real |h|'s skew means the true
shutoff rate runs higher than this symmetric estimate and the true
fire rate runs lower -- use it for an overall crossing-rate budget,
not a fire/shutoff split. Validated against a real simulation with a
known |h| distribution in
``tests/unit/python/test_energy_decay.py::TestDecayApproximateFiringRate``
(order-of-magnitude agreement, per the caveats above).

See ``tests/unit/python/test_energy_decay.py`` for the full test suite:
constructor-validation (rejects ``decay<0`` and ``drive<=2*decay``),
backward-compatibility (``decay=0`` is bit-exact with prior behavior),
both escape guarantees (permanently-quiet reaches fire, permanently
-loud reaches shutoff), the healthy-population concentration fix
(stationary std shrinks >2x under decay vs without, on the same
i.i.d.-|h| population), and the approximate-rate validation above.

.. _apply_energy_dynamics.aux_loss_zero_init_escape:

``aux_loss``: the zero-init escape proof
-------------------------------------------

*ID:* ``apply_energy_dynamics.aux_loss_zero_init_escape``

Setting ``loss = aux_loss`` for every layer is sufficient for
training. Proof for the chain ``x ->[ED]-> x_out ->[W]-> y ->[ED]``:

.. code-block:: text

   c_j          = e_j + drive + noise_j       (independent of h)
   new_energy_t = c_j - activation_cost * y_j (linear surrogate)
   energy_loss  = (alpha/2) * sum((new_energy_t_j - tau)^2)

   d(loss)/d(W_ji) = alpha * (new_energy_t_j - tau) * (-gamma) * x_out_i

Zero-init escape has two independent mechanisms:

1. Each layer's own ``aux_loss``:
   ``d(loss)/d(h) = alpha*(c-gamma*h-tau)*(-gamma)``. ``c ~ drive`` at
   init, so ``(drive-tau) ~ -0.85 != 0`` from step 1 onward. This
   reaches upstream weights immediately, before any firing.
2. Fire-together-wire-together: once neurons fire (``~2.0/drive ~ 14``
   steps), ``x_out_i = 2.0`` makes ``d(aux_loss_y)/d(W_ji)`` non-zero
   for the NEXT layer.

These two mechanisms are complementary, not the same path.

Zero-loss target is ``new_energy_t = tau`` (the homeostatic setpoint).
Push direction and magnitude depend on running energy history -- not
just ``sign(h)`` -- producing genuine homeostatic drive rather than
simple weight decay. In RNNs/agents the network can learn to take
actions that bring future inputs into the comfort zone.

Learning rule: ``x_out_i`` fires AND ``y_j`` needs more drain ->
``W_ji`` grows (fire together, wire together).

The physical energy update still uses ``np.abs(h_dz)`` -- only the
gradient path changes. ``kl_loss`` has no ``h``-gradient (discrete
mask); added as a plain float, ``_coerce`` promotes it when summed
with ``energy_loss``.

The quadratic loss form targets exactly ``setpoint`` (tau) for zero
loss:

.. code-block:: text

   L_j = (alpha/2) * (new_energy_t_j - tau)^2
   d(L)/d(W_ji) = alpha * (new_energy_t_j - tau) * (-gamma) * x_out_i

At zero init, ``new_energy_t_j ~ drive``, so ``(drive - tau)`` is a
non-zero constant (e.g. ``0.15 - 1.0 = -0.85``), giving non-zero
gradients immediately. The zero-crossing is at
``new_energy_t = tau`` -- the homeostatic setpoint. Push direction
depends on history (running energy) and upstream activity, not just on
the sign of ``h``, which produces richer dynamics in RNNs/agents.

Human note: this actually pulls ``e`` to ``t``, not ``|e|`` to ``t``.
To pull ``|e|`` to ``t``, we would need
``energy_loss = (reactivity/2.0) * (new_energy_t.abs() - setpoint).pow(2).sum()``,
but that's complicated. Doing that would allow neurons at ``e=t`` to
fire rapidly and go to ``e=-t`` quickly, but there doesn't seem to be
much actual benefit to that.

.. _apply_energy_dynamics.gather_not_mask:

Real bug: a multiplicative stale-mask lets ``inf * 0.0 == nan`` poison the whole loss
------------------------------------------------------------------------------------------

*ID:* ``apply_energy_dynamics.gather_not_mask``

``energy_loss`` is restricted to STALE positions via ``gather()`` (true
topological exclusion), NOT ``expr * stale_mask``. Confirmed directly
this matters, not just style: L1-sparsity's own known unbounded-output
tendency can push ``abs(h)`` large enough at an AWAKE position (never
corrected by any energy mechanism while masked off) that
``(new_energy_t-setpoint)**2`` overflows to ``inf`` in float32 -- and
``inf * 0.0 == nan``, so a plain multiplicative mask does NOT protect
against contamination; the nan poisons the whole ``.sum()`` and thus
the ENTIRE ``aux_loss`` gradient, for every parameter, awake or stale.
``gather()`` never evaluates ``abs(h)`` at excluded positions in the
first place, so this can't happen no matter how large an awake
neuron's ``h`` grows.

.. code-block:: python

   # as of PR (energy.py, this docs pass):
   stale_idx = np.where(stale)[0]
   if len(stale_idx) > 0:
       c_stale_np = (energy_flat + drive + noise)[stale_idx]
       c_stale_t = Tensor(c_stale_np.astype(dtype), backend=h.backend)
       h_stale = gather(h, stale_idx)  # never touches excluded positions
       new_energy_t_stale = c_stale_t - activation_cost * abs(h_stale)
       energy_loss = (reactivity / 2.0) * ((new_energy_t_stale - setpoint) ** 2).sum()
   # WRONG: computing over the full population and multiplying by a mask,
   # e.g. `((new_energy_t - setpoint) ** 2 * stale_mask).sum()` -- an
   # overflowed awake-position term is still evaluated, and inf*0.0==nan
   # poisons the sum regardless of the mask.

.. _apply_energy_dynamics.kept_indices:

``kept_indices``: the gate decision IS the sparsity decision
----------------------------------------------------------------

*ID:* ``apply_energy_dynamics.kept_indices``

Flat (raveled) indices into ``h``'s original shape of every position
gating kept alive (normal + fired + shutoff-but-kept), sorted
ascending. This IS the gate decision energy already made -- the
intended source for building a sparse (CSR) representation of ``h``
for the next consumer, using ``h``'s PRE-gating values at these
indices (not ``h_out``'s post-gating fire/shutoff constants), rather
than re-deriving sparsity via an independent top-k pass that could
disagree with what energy actually decided.

``EnergyDynamics.forward`` caches this as ``self.kept_indices`` on
every call.

branching-ratio trackers
--------------------------

.. _branching_ratio_tracker.model:

The branching-with-immigration model and why recurrent-only activity matters
----------------------------------------------------------------------------------

*ID:* ``branching_ratio_tracker.model``

``BranchingRatioTracker`` and ``EMABranchingRatioTracker`` estimate the
branching ratio ``m`` of a self-propagating activity process from a
scalar activity count fed in once per step. Background:
``a[t+1] = m*a[t] + h`` models activity as a branching process with
immigration -- ``m`` is the self-propagation (recurrent) factor, ``h``
an external drive. ``m in [0.97, 0.99]`` ("near-critical") is the
intended healthy operating band for a genuinely self-sustaining
recurrent pathway; ``m`` near 0 means activity is being carried
entirely by fresh external drive each step, with no real recurrent
memory.

Identifiability note (why this exists as its own tracker, not a stat
computed on ``SparseRNNCell``'s combined ``h``): if fed the COMBINED
activity of ``input_proj(obs) + recurrent(state)``, this estimate
cannot distinguish "the recurrent pathway genuinely self-propagates"
from "fresh input alone keeps activity in-band while the recurrent
branching factor is silently 0" -- both produce statistically
identical activity sequences once mixed. Feed this tracker
``recurrent(state)``'s OWN activity, measured BEFORE it's summed with
``input_proj(obs)``'s contribution, to get a meaningful answer. See
``SparseRNNCell.forward`` for the split measurement this is meant to
be used with.

Estimator: single-lag OLS slope of ``a[t+1]`` on ``a[t]`` over a
sliding window (``BranchingRatioTracker``) or an EMA-streaming variant
(``EMABranchingRatioTracker``) -- a simplified, single-lag version of
the multistep-regression (MR) estimator (Wilting & Priesemann) that
method is otherwise named after; this implementation does not do the
multi-lag extrapolation MR uses to correct for subsampling bias, which
matters more at large scale than it does for the per-region window
sizes this is intended for. Treat ``branching_ratio()`` as a useful
trend/regime indicator, not a publication-grade MR estimate.

``avalanche_sizes()`` (``BranchingRatioTracker`` only) extracts
consecutive-nonzero-activity run lengths from the current history
window -- a power-law-tail in this distribution is the actual
falsifiable signature of self-organized criticality (Bak, Tang &
Wiesenfeld 1987; Beggs & Plenz 2003), independent of whether
``branching_ratio()`` alone looks healthy. ``EMABranchingRatioTracker``
does NOT implement this: that check inherently needs a retained
sequence of raw activity values, which an O(1) EMA state cannot
reconstruct by construction -- run a ``BranchingRatioTracker``
alongside if that check is wanted.

``EMABranchingRatioTracker``'s ``alpha`` decay rate is the direct
tradeoff ``BranchingRatioTracker``'s ``window`` only offers indirectly:
large alpha = fast response to a changing regime but noisy/short
effective memory; small alpha = smooth long-term trend but slow to
notice a real regime shift. Want both a fast and a long-term read at
once? Run two instances side by side at different alphas (e.g.
``alpha=0.2`` "fast" + ``alpha=0.02`` "slow") rather than looking for a
single-instance dual-timescale mode -- composition over a wider
single-class API, keeping each instance's semantics simple.


.. _apply_energy_dynamics.soft_kl:

Soft-count KL priors, with a gradient (``kl_mode``)
-----------------------------------------------------

*ID:* ``apply_energy_dynamics.soft_kl``

``kl_mode="count"`` (the function's default, the old behavior) computes ``precision *
KL(hard active share || density)`` from a count. It is a logged number with no gradient.
``kl_mode="soft"`` (``EnergyDynamics``' default) replaces the count with a soft one:

- the gate stays hard, since which units are kept is energy's decision;

- a normally kept unit counts ``soft_active(|h|) = sigmoid((|h| - kl_threshold) / kl_width)``;

- fired and held-shut-off units count 1, since their output is a constant.

Two KLs are then computed on the soft count, both with a gradient:

- population: per token, the active share against ``density``, averaged over tokens;

- per unit: each unit's rate over the call's tokens against ``density``
  (``apply_energy_dynamics.unit_kl``).

Rows are all leading dims of ``h`` (tokens) and units are the last dim; only stale units count.
``kl_width = kl_threshold / 5`` so a silent unit counts 0.007. The helpers ``kl_bernoulli``,
``soft_active``, ``population_kl`` and ``unit_kl`` match sili_quartz's ``energy.py`` formula for
formula (sili_quartz's duplicates sim imports its copy).

Each prior catches duplicate neurons the other cannot see (`bend_proofs/kl_duplicates
<https://github.com/SimLeek/sili_quartz/blob/research/energy-controller/bend_proofs/kl_duplicates/README.md>`_):

- co-firing copies swing the per-token count (population);

- copies of a frequent feature both sit above density (per unit).

Under stochastic training, planted duplicates die out with either prior (0-5% survive with both,
38-59% without; `results <https://github.com/SimLeek/sili_quartz/blob/research/energy-controller/docs/results/2026-12-06-kl-duplicates-sim.md>`_). They still do
inside the energy system (`energy arm <https://github.com/SimLeek/sili_quartz/blob/research/energy-controller/docs/results/2026-12-07-kl-energy-arm.md>`_).

Cost: where a plain layer wastes no units, the priors cost capacity (effective size 0.74-0.80 at
density 0.25, 0.5-0.65 at density 0.1). Where it loses units (a high learning rate), per-unit KL
keeps them all, about 12% effectively larger
(`capacity <https://github.com/SimLeek/sili_quartz/blob/research/energy-controller/docs/results/2026-12-08-capacity.md>`_). ``density`` is a capacity knob: match the
data's real activity, not a small fixed number.

.. _apply_energy_dynamics.unit_kl:

Per-unit rate KL (``unit_precision``)
--------------------------------------

*ID:* ``apply_energy_dynamics.unit_kl``

``EnergyDynamics(unit_precision=None)`` (the default) uses the same strength as ``precision``:
both KLs, the measured setting. 0 turns it off. The unit's running rate (``unit_rate``, an EMA at
``rate_decay``) is kept for logging. The gradient uses this call's rate. In ``kl_mode="count"``
the per-unit term is a logged value from the hard count, like the population one.

.. _apply_energy_dynamics.reactivity_per_token:

The setpoint error is per token
-------------------------------

*ID:* ``apply_energy_dynamics.reactivity_per_token``

``energy_loss`` is summed over units and averaged over the call's tokens (rows of ``h``), so one
``reactivity`` means the same pull against a mean task loss at any window length (sili_quartz PR #8
review, 2026-12-08). Until then it was a sum over tokens, so its pull grew as ``reactivity x
tokens``; that product is today's ``reactivity``, and a one-token call (sili's usual loop) is
unchanged. Default ``REACTIVITY_DEFAULT = 0.03``. In sili_quartz's duplicates sim
(`setpoint vs KL <https://github.com/SimLeek/sili_quartz/blob/research/energy-controller/docs/results/2026-12-08-setpoint-vs-kl.md>`_):

- the best codes sat at ~0.02-0.03;

- reconstruction degraded from ~0.03;

- the code collapsed between 0.2 and 1.0;

- this held at 64, 256 and 1024 tokens per step, any decay / cost (energy sits clipped), and with
  the number of units barely mattering.

``check_reactivity`` (called by ``EnergyDynamics.forward``) warns above 0.1 and raises above
``reactivity_limit`` (default 1.0; None turns it off for ablations), on the per-token value.

Roles (user, 2026-12-08): the setpoint error, with forced fire and shut-off, extinguishes
pathological attractors and boosts never-firing neurons. The KL priors stop neurons sharing one
activation or meaning. They are separate general problems, so both are needed. In the sim (behind
SiLU, `capacity, section 4 <https://github.com/SimLeek/sili_quartz/blob/research/energy-controller/docs/results/2026-12-08-capacity.md>`_):

- every arm that stayed stable at a 30x learning rate had the setpoint;

- the KL arms without it did worse than plain;

- fire / shut-off without the setpoint diverged.

Proven sign results for a duplicate pair (`bend_proofs/setpoint_vs_kl
<https://github.com/SimLeek/sili_quartz/blob/research/energy-controller/bend_proofs/setpoint_vs_kl/README.md>`_):

- the setpoint pulls the pair toward equal shares, and the setpoint value cancels;

- the per-unit KL keeps a duplicate over a silent spare below a crossover rate.

In training, pairs separate by reassignment with both units still on, so the two do not fight in
practice.
