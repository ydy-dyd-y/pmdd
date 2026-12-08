import numpy as np
import copy

def est_X(learning, action_selection, **kwargs):
    MDP = kwargs
    choice_sim = MDP['choices']
    outcome_sim = MDP['outcomes']
    nmax_pumps_emp = MDP['nmax_pumps_emp']
    Ntrial = MDP['Ntrial']
    T = choice_sim.shape[0] # Ntrial * (nmax_pumps_emp + 1)
    prior = MDP['prior']

    denominator = int(T / Ntrial)
    efe_pol_whole = [] 
    probs_act_whole = []
    posterior_whole = []
    beta_change_res = []
    F_res = [] 
    gi_res = []
    try:
        gi_trial = round(MDP['nmp_emp'] * 10)
    except:
        gi_trial = nmax_pumps_emp
    for ti in range(T):
        t, h = divmod(ti, denominator)
        if h == 0: # (first pumping in each trial)
            prev_prior = prior
            prev_choice = 0
        if prev_choice == 0:
            h_tup = (h, gi_trial)
            _, probs_act, beta_change, F, efe_pol, gi, gi_trial = action_selection(h_tup, 
                                                prior, prev_prior)
            outcomes = outcome_sim[ti]
            choice = choice_sim[ti]
            posterior = learning(h, outcomes, prior, choice) # float64[2]
            prev_prior = copy.deepcopy(prior)
            prior = copy.deepcopy(posterior)
            
            probs_act_whole.append(probs_act)
            posterior_whole.append(posterior)
            beta_change_res.append(beta_change)
            efe_pol_whole.append(efe_pol)
            F_res.append(F)
            gi_res.append(gi)
        else: # stop (1)
            prior = posterior
            probs_act_whole.append(np.zeros(2))
            posterior_whole.append(np.ones((nmax_pumps_emp + 1, 2)))
            efe_pol_whole.append(np.zeros(2))
            gi_res.append(0)
            if type(F) == np.ndarray:  #"efegc"
                beta_change_res.append(np.zeros(beta_change.shape))
                F_res.append(np.zeros(2))
            else:  # "efeX"
                beta_change_res.append(0)
                F_res.append(0)
        prev_choice = choice_sim[ti]

    return efe_pol_whole, probs_act_whole, posterior_whole, beta_change_res, F_res, gi_res

def sim_X(learning, action_selection, T, **kwargs):
    from environment import generative_process_bart as gp
    class ProcessX:
        def __init__(self, params):
            self.params = params

        def __call__(self, *args):
            return gp(*args, **self.params)
    Ntrial = kwargs['Ntrial']
    nmax_pumps = kwargs['nmax_pumps']
    nmax_pumps_emp = kwargs['nmax_pumps_emp']
    process = ProcessX({'nmax_pumps': nmax_pumps})
    
    prior = kwargs['prior']
    prev_choice = 0
    prev_outcomes = 0

    posterior_whole = np.zeros((T, 2))
    choi_whole = np.zeros((T, 1))
    outc_whole = np.zeros((T, 1))
    denominator = int(T / Ntrial)
    
    efe_pol_whole = []
    probs_act_whole = []
    posterior_whole = []
    beta_change_res = []
    F_res = []
    gi_res = []
    try:
        gi_trial = round(kwargs['nmp_emp'] * 10)
    except:
        gi_trial = nmax_pumps_emp
    for ti in range(T):
        t, h = divmod(ti, denominator)
        if h == 0:
            prev_prior = prior
            prev_choice = 0
            pop_state = 0 # Placeholder value for the process argument
        if prev_choice == 0:
            h_tup = (h, gi_trial)
            selected_choice, probs_act, beta_change, F, efe_pol, gi, gi_trial = action_selection(h_tup, 
                                                                prior, prev_prior)  
            
            outcomes, choice, pop_state = process(selected_choice, h, prev_outcomes, pop_state)  # outcomes ; float64[3]
            posterior = learning(h, outcomes, prior, choice)
            prev_prior = prior
            prev_outcomes = outcomes
            prior = posterior
            
            efe_pol_whole.append(efe_pol) 
            probs_act_whole.append(probs_act)
            posterior_whole.append(posterior)
            beta_change_res.append(beta_change)
            F_res.append(F)
            gi_res.append(gi)
        else:
            prev_outcomes = 0
            efe_pol_whole.append(np.zeros(2)) 
            probs_act_whole.append(np.zeros(2))
            posterior_whole.append(np.ones((nmax_pumps_emp + 1, 2)))
            if type(F) == np.ndarray:  #"efegc"
                beta_change_res.append(np.zeros(beta_change.shape))
                F_res.append(np.zeros(2))
            else:  # "efeX"
                beta_change_res.append(0)
                F_res.append(0)
            gi_res.append(0)
        prev_choice = choice
        choi_whole[ti] = prev_choice
        outc_whole[ti] = prev_outcomes

    return efe_pol_whole, probs_act_whole, posterior_whole, beta_change_res, F_res, gi_res, choi_whole, outc_whole
