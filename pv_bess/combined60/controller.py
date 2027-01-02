"""Single public construction point for the frozen Combined-60 controller."""
from .mpc import PilotAgent

CONTROLLER_NAME = "19B_combined_thr60"
TAIL = .10626
NATIVE_DEGRADATION_EUR_MWH = 20.
EXTRA_CYCLING_EUR_MWH = 40.

def make_controller(env, fs, cache, probs, policy, value, *, audit=False):
    """Build the original non-RL Exp20 teacher. Enable audit for evaluation."""
    a = PilotAgent(env, fs, cache, [], "original", True, True, value, .5, 25.,
        backed_trade=False, rt_tracking="all", imbalance_reward=False,
        synthetic_policy=policy, synthetic_probabilities=probs,
        audit_sidc=False, midnight_value=TAIL, feasibility_recovery=True,
        cycling_penalty_eur_mwh=EXTRA_CYCLING_EUR_MWH)
    a.config.reserve_buffer_mode = "proportional"
    a.config.feasibility_recovery = True
    a.config.terminal_energy_value_eur_per_kwh = TAIL
    a.config.throughput_penalty_eur_mwh += NATIVE_DEGRADATION_EUR_MWH
    a.audit_sidc = bool(audit)
    return a
