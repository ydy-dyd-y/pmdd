import numpy as np
from numpy import random

def softmax_4par(h, beliefs, beliefs_prev, tau, rt, eta, phi, nmax_pumps):
    a = beliefs_prev[0] 
    b = beliefs_prev[1]
    p_suc = (phi + a * eta) / (1 + (a + b) * eta)
    if p_suc == 0:
        p_suc = np.finfo(float).eps
    omega = - rt / np.log(p_suc)  # p 증가할 수록 증가
    p_pump = 1 / (1 + np.exp(tau * (h + 1 - omega))) # p_pump
    probs_act = np.array([p_pump, 1 - p_pump])
    choice = random.choice(a = probs_act.shape[0], p = probs_act) # 0 : pump, 1 : stop
    F = 1
    return choice, probs_act, tau, F, omega

def softmax_ewmv(h, beliefs, beliefs_prev, tau, la, eta, phi, rp, nmax_pumps):
    a = beliefs_prev[0]  # beleifs
    b = beliefs_prev[1]
    if a + b == 0:
        p_burst = phi
    else:
        p_burst = phi + (1 - np.exp(-(a + b) * eta)) * ((b) / (a + b) - phi)
        
    U_pump = (1 - p_burst) - p_burst * la * h + rp * p_burst * (1 - p_burst) * (1 + la * h)**2
    U_trans = 0

    p_pump = 1 / (1 + np.exp(tau * (U_trans - U_pump))) # p_pump
    
    probs_act = np.array([p_pump, 1 - p_pump])
    choice = random.choice(a = probs_act.shape[0], p = probs_act) # 0 : pump, 1 : stop

    F = 1
    return choice, probs_act, tau, F, U_pump

def spm_softmax(x):
    x = np.exp(x - x.max())
    y = x / x.sum()
    return y

def o_cal(ra, sig, h, nmax_pumps):
    x = np.arange(nmax_pumps + 2) #gi_trial + 2)
    o_fail = -np.ones(len(x)) * (((h / (nmax_pumps + 1))) ** sig) * ra
    o_stop = ((x / (nmax_pumps + 1)) ** sig) 
    #o_fail = -(x ** sig)
    #o_stop = x ** sig
    o_t = np.stack((o_fail, o_stop), axis=1).flatten()
    return o_t

def G_X(beliefs, ra, sig, h, gi_trial, nmax_pumps):
    eps = np.finfo(float).eps
    num_pol = gi_trial + 1 - h

    current_beliefs = beliefs[h:gi_trial + 1, :]
    p_succ_mean = current_beliefs[:, 0] / current_beliefs.sum(axis=1)
    p_burst_mean = 1 - p_succ_mean  # (num_pol, )
    o_t = o_cal(ra, sig, h, nmax_pumps)
    o_t = o_t[2 * h:2 * (gi_trial + 2)]
    pref_dist = spm_softmax(o_t) # 항상 (gi_trial + 2) 개로 한 trial 안에서는 일정
    pref_dist = np.maximum(pref_dist, eps)
    
    cum_survival = np.cumprod(p_succ_mean)
    survival_rate = np.ones(num_pol)
    survival_rate[1:] = cum_survival[:-1]

    adj_p_burst = p_burst_mean * survival_rate
    adj_p_succ = p_succ_mean * survival_rate  # 성공하고 Stop하는 확률

    # 3. 행렬 채우기 (기존 로직과 동일하되, 보정된 확률(adj_)을 사용)
    qs_raw = np.zeros(((num_pol + 1), (num_pol + 1) * 2))
    qs_raw[0, 1] = 1  # stop right now -> 0s

    # Stop 확률 채우기 (홀수 컬럼)
    pi_indices = np.arange(1, num_pol + 1)
    stop_cols = 2 * pi_indices + 1
    qs_raw[pi_indices, stop_cols] = adj_p_succ

    # Burst 확률 채우기 (짝수 컬럼)
    # 기존 p_burst_mean 대신 보정된 adj_p_burst를 타일링합니다.
    burst_grid = np.tile(adj_p_burst, (num_pol, 1)) 
    mask = np.tril(np.ones((num_pol, num_pol), dtype=bool))
    qs_raw[1:, 2::2] = np.where(mask, burst_grid, 0)
    #print(h, qs_raw.shape, pref_dist.shape, qs_raw)

    qs_safe = np.maximum(qs_raw, eps)
    inner_sum = np.sum(qs_raw * np.log(qs_safe), axis=1)
    qs_sum = np.sum(qs_raw, axis=1)
    H = inner_sum * qs_sum
    
    KL = np.sum(qs_raw * (np.log(qs_safe) - np.log(pref_dist)), axis=1)
    efe_pol = KL + H
    
    return efe_pol

def F_X_optimized(beliefs_prev, beliefs, t, num_pol, gi):
    eps = np.finfo(float).eps
    pb_prev = beliefs_prev[:, 1] / np.sum(beliefs_prev, axis=1)
    pb = beliefs[:, 1] / np.sum(beliefs, axis=1)
    
    num_pol = num_pol + 1
    F = np.zeros(2)
    if t > 0:
        t_adj = t - 1
        
        p_surv_prev_all = np.cumprod(1 - pb_prev[t_adj])
        p_surv_all = np.cumprod(1 - pb[t_adj])
        
        ps_prev = p_surv_prev_all[0]
        ps = p_surv_all[0]
        dist_ps_prev = np.array([ps_prev, 1 - ps_prev])
        dist_ps = np.array([ps, 1 - ps])
        F_stop = (dist_ps * np.log(np.maximum(dist_ps, eps) / np.maximum(dist_ps_prev, eps))).sum()

        # j가 num_pol을 넘지 않도록 제한 (인덱스 에러 방지 핵심)
        j = gi
        if t_adj < j:
            # 2. Survival Probability 계산
            # range(t_adj, j) 구간의 확률들
            p_surv_prev_all = np.cumprod(1 - pb_prev[t_adj:j])
            p_surv_all = np.cumprod(1 - pb[t_adj:j])
            
            # p_surv_all에서 해당 k값들에 맞는 슬라이싱
            # k_range의 길이는 k_end - (t_adj + 1)
            ps_prev = p_surv_prev_all[-1]
            ps = p_surv_all[-1]
            
            # KL-Divergence (k_range 구간)
            term0 = ps * np.log(np.maximum(ps, eps) / np.maximum(ps_prev, eps))
            term1 = (1 - ps) * np.log(np.maximum(1 - ps, eps) / np.maximum(1 - ps_prev, eps))
            F_pump = (term0 + term1)
        
        F = np.array([F_stop, F_pump])

    return  F

def efe_selection_X(h, beliefs, beliefs_prev, gamma, ra, sig, nmax_pumps):
    h, gi_trial = h
    gi_trial = np.maximum(gi_trial, h + 1)
    efe_pol = G_X(beliefs, ra, sig, h, gi_trial, nmax_pumps) 
    gi = np.argmin(efe_pol[1:]) + 1
    if h == 0:
        gi_trial = np.minimum(gi + 10, nmax_pumps)
    efe_pol = np.array([efe_pol[0], efe_pol[gi]])
    alpha = 4 / gamma
    probs_act = spm_softmax(-alpha * efe_pol)
    probs_act = 1 - probs_act
    choice = random.choice(a = probs_act.shape[0], p = probs_act) # 0 : pump, 1 : stop
    
    F = 1
    return choice, probs_act, gamma, F, efe_pol, gi + h, gi_trial

def efe_selection_gc(h, beliefs, beliefs_prev, beta0, ra, sig, nmax_pumps, psi = 2, Ni = 20):
    h, gi_trial = h
    gi_trial = np.maximum(gi_trial, h + 1)
    efe_pol = G_X(beliefs, ra, sig, h, gi_trial, nmax_pumps)
    gi = np.argmin(efe_pol[1:]) + 1
    if h == 0:
        gi_trial = np.minimum(gi, nmax_pumps)
    efe_pol = np.array([efe_pol[0], efe_pol[gi]])
    F = F_X_optimized(beliefs_prev, beliefs, h, gi_trial, gi + h) # (2, )
    ## gamma update
    alpha = 4
    beta_prior = beta0
    beta_change = np.zeros(Ni)
    for ni in range(Ni):
        gamma = 1 / beta_prior
        pi_0 = spm_softmax(- gamma * efe_pol)
        pi_post = spm_softmax(- gamma * efe_pol - F)
        G_error = ((pi_post - pi_0) * (-efe_pol)).sum()    # eg

        beta_update = beta_prior - beta0 + G_error    # dFdg
        beta_posterior = beta_prior - beta_update / psi    # qb  ; Newton-Raphson step
        beta_change[ni] = beta_prior
        beta_prior = beta_posterior
    
    pi_post[np.where(pi_post == 0)] = np.finfo(float).eps
    probs_act = spm_softmax(alpha * np.log(pi_post))
    probs_act = 1 - probs_act
    choice = random.choice(a = probs_act.shape[0], p = probs_act) # 0 : pump, 1 : stop

    return choice, probs_act, beta_change, F, efe_pol, gi + h, gi_trial