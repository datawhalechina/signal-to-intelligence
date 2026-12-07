"""Test grouped advantages, clipping and reference-policy penalties."""

import numpy as np
import pytest


def test_group_statistics_and_zero_variance(load_code_module):
    m=load_code_module('code/ch05_llm_basics/grpo_math.py')
    assert np.allclose(m.relative_advantages([1,0,1,0]),[1,-1,1,-1])
    assert np.allclose(m.relative_advantages([1,1,1,1]),0)
    assert np.allclose(m.relative_advantages([11,10,11,10]),m.relative_advantages([1,0,1,0]))
    for values in ([1],[],[1,np.nan],[0,np.inf]):
        with pytest.raises(ValueError): m.relative_advantages(values)


def test_clipping_both_signs_and_exact_kl(load_code_module):
    m=load_code_module('code/ch05_llm_basics/grpo_math.py')
    assert np.allclose(m.clipped_terms([.6,.6,1.4,1.4],[1,-1,1,-1]),[.6,-.8,1.2,-1.4])
    p=np.array([.3,.2,.3,.2]); q=np.full(4,.25)
    assert m.exact_kl(p,p)==0
    assert m.exact_kl(p,q)==pytest.approx(float(np.sum(p*np.log(p/q))))
    assert m.run_experiment()['parameter_update'] is False
    assert m.run_experiment()['model_sampling'] is False
    zero=m.surrogate(p,q,q,np.arange(4),[1,1,1,1])
    assert zero<0  # Zero reward advantage does not remove the reference penalty.
    for bad in ([0,.5,.25,.25],[.2,.2,.2,.2]):
        with pytest.raises(ValueError): m.exact_kl(bad,q)


def test_current_old_and_reference_have_separate_roles(load_code_module):
    m=load_code_module('code/ch05_llm_basics/grpo_math.py')
    p=np.array([.3,.2,.3,.2]); old=np.full(4,.25)
    a=m.surrogate(p,old,old,np.arange(4),[1,0,1,0])
    b=m.surrogate(p,old,p,np.arange(4),[1,0,1,0])
    assert b>a
