"""Per-pair terms. Arithmetic works on individual numbers or batches of tensors."""
import math


def win_rates_from_scores(scores):
    """Mean Bradley–Terry win rate against all K responses, including self (1/2)."""
    def sigmoid(x):
        z = math.exp(-abs(x))
        return (1.0 if x >= 0 else z) / (1.0 + z)

    return [sum(sigmoid(s - other) for other in scores) / len(scores) for s in scores]


def dpo_logit(chosen, rejected, ref_chosen, ref_rejected, beta):
    """The DPO loss is softplus of the negative logit."""
    return beta * ((chosen - rejected) - (ref_chosen - ref_rejected))


def onpo_loss(chosen, rejected, anchor_chosen, anchor_rejected, eta):
    gap = (chosen - rejected) - (anchor_chosen - anchor_rejected)
    return (gap - eta / 2) ** 2


def sppo_loss(chosen, rejected, prev_chosen, prev_rejected, p_chosen, p_rejected, eta):
    """Sum of the two residual squares, as used for both SPPO recipes."""
    chosen_error = (chosen - prev_chosen) - eta * (p_chosen - 0.5)
    rejected_error = (rejected - prev_rejected) - eta * (p_rejected - 0.5)
    return chosen_error ** 2 + rejected_error ** 2
