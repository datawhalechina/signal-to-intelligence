"""Fixed one-token GRPO surrogate arithmetic; no LLM sampling or training."""
import json
import numpy as np


def relative_advantages(rewards, epsilon=1e-8):
    values = np.asarray(rewards, dtype=float)
    if values.ndim != 1 or values.size < 2 or not np.isfinite(values).all():
        raise ValueError('Provide at least two finite rewards for ONE prompt')
    if type(epsilon) not in (int, float) or not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError('epsilon must be positive and finite')
    return (values-values.mean()) / (values.std(ddof=0)+epsilon)


def clipped_terms(ratios, advantages, clip=0.2):
    ratios, advantages = np.asarray(ratios,dtype=float), np.asarray(advantages,dtype=float)
    if (ratios.ndim != 1 or ratios.shape != advantages.shape or not ratios.size
            or not np.isfinite(ratios).all() or not np.isfinite(advantages).all() or np.any(ratios<=0)):
        raise ValueError('Positive finite ratios and matching finite advantages required')
    if type(clip) not in (int,float) or not np.isfinite(clip) or not 0<clip<1:
        raise ValueError('clip must be finite and in (0, 1)')
    return np.minimum(ratios*advantages, np.clip(ratios,1-clip,1+clip)*advantages)


def probabilities(values):
    values = np.asarray(values,dtype=float)
    if (values.ndim!=1 or not values.size or not np.isfinite(values).all()
            or np.any(values<=0) or not np.isclose(values.sum(),1,rtol=1e-12,atol=1e-12)):
        raise ValueError('Strictly positive normalized probabilities required')
    return values


def exact_kl(current, reference):
    current, reference = probabilities(current), probabilities(reference)
    if current.shape!=reference.shape: raise ValueError('Same action space required')
    return float(np.sum(current*(np.log(current)-np.log(reference))))


def surrogate(current, old, reference, actions, rewards, beta=.05, clip=.2):
    current, old, reference = map(probabilities,(current,old,reference))
    actions = np.asarray(actions)
    rewards = np.asarray(rewards,dtype=float)
    if current.shape!=old.shape or current.shape!=reference.shape: raise ValueError('Same action space required')
    if (actions.ndim!=1 or actions.dtype.kind not in 'iu' or actions.shape!=rewards.shape
            or np.any(actions<0) or np.any(actions>=len(current))):
        raise ValueError('One valid action index for each group reward required')
    if type(beta) not in (int,float) or not np.isfinite(beta) or beta<0: raise ValueError('Finite nonnegative beta required')
    advantage = relative_advantages(rewards)
    # Exact KL over the finite action space, not a sampled token KL estimator.
    return float(clipped_terms(current[actions]/old[actions],advantage,clip).mean()-beta*exact_kl(current,reference))


def run_experiment():
    old = np.full(4,.25)
    current = np.array([.30,.20,.30,.20])
    reference = old.copy()
    rewards = np.array([1.,0.,1.,0.])
    advantage = relative_advantages(rewards)
    return {'data_kind':'fixed_one_token_surrogate_arithmetic',
            'rewards':rewards.tolist(), 'population_std':float(rewards.std(ddof=0)),
            'advantages':advantage.tolist(), 'old_probabilities':old.tolist(),
            'current_probabilities':current.tolist(), 'reference_probabilities':reference.tolist(),
            'ratios':(current/old).tolist(),
            'terms':clipped_terms(current/old,advantage).tolist(),
            'exact_kl':exact_kl(current,reference),
            'objective':surrogate(current,old,reference,np.arange(4),rewards),
            'zero_variance_advantages':relative_advantages([1,1,1,1]).tolist(),
            'sign_check':clipped_terms([.6,.6,1.4,1.4],[1,-1,1,-1]).tolist(),
            'parameter_update':False, 'model_sampling':False}


if __name__=='__main__': print(json.dumps(run_experiment(),ensure_ascii=False,indent=2))
