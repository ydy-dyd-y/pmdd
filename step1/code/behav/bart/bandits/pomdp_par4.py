import numpy as np

__all__ = [
    'sim_X',
    'est_X', 
]

def est_X(learning, action_selection, **kwargs):
    MDP = kwargs
    choice_sim = MDP['choices']
    outcome_sim = MDP['outcomes']
    Ntrial = MDP['Ntrial']
    T = choice_sim.shape[0] # Ntrial * (nmax_pumps_emp + 1)
    prior = np.zeros(2)  
    # 안터질 확률 theta에 대한 베타분포의 두 파라미터; 나중에 파라미터로 추정하도록 변경할수도 / 1,1부터 inf가 안생김
                            # "안터질 확률의 평균, 분산"으로 정규분포로 표현하고 싶다면, learning_min_Free 내부에서 이렇게 한번 더 prior를 정규분포 식으로 transform하는 단계를 거치는게 나을 듯함.
    #prev_choice = choice_sim[0]   # 0 : Pumpping
    prev_prior = prior

    denominator = int(T / Ntrial)
    efe_pol_whole = []
    probs_act_whole = []
    posterior_whole = []
    beta_change_res = []
    F_res = []
    gi_res = []
    for ti in range(T):
        t, h = divmod(ti, denominator)
        if h == 0: # (first pumping in each trial)
            prev_choice = 0
            if ti != 0:
                prev_prior = posterior  # for target evaluation in 4par model.
        if prev_choice == 0:
            _, probs_act, beta_change, F, omega = action_selection(h, prior, prev_prior)
            outcomes = outcome_sim[ti, :]  # float64[3]
            choice = choice_sim[ti]
            posterior = learning(outcomes, prior, choice) # float64[2]
            efe_pol_whole.append(omega) # 각 trial 시작 전 예정하는 펌프 횟수
            #prev_prior = prior
            prior = posterior
            probs_act_whole.append(probs_act)
            posterior_whole.append(posterior)
            beta_change_res.append(beta_change)
            F_res.append(F)
            gi_res.append(0)
        else: # stop (1)
            prior = posterior
            probs_act_whole.append(np.zeros(2))
            posterior_whole.append(np.zeros(2))
            efe_pol_whole.append(0) 
            beta_change_res.append(0)
            F_res.append(0)
            gi_res.append(0)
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
    process = ProcessX({'nmax_pumps': nmax_pumps})
    
    prior = np.zeros(2) 
    prev_choice = 0 # CONTROL_NAMES = ["Pumping", "Stop and saving"(, "start")]
    prev_prior = prior
    prev_outcomes = np.zeros(3)

    posterior_whole = np.zeros((T, 2))
    choi_whole = np.zeros((T, 1))
    outc_whole = np.zeros((T, 3))
    denominator = int(T / Ntrial)
    
    efe_pol_whole = []
    probs_act_whole = []
    posterior_whole = []
    beta_change_res = []
    F_res = []
    for ti in range(T):
        t, h = divmod(ti, denominator)
        if h == 0:
            prev_choice = 0
            pop_state = 0 # process 인자에 들어가서 넣어주는 의미 없는 값
            if ti != 0:
                prev_prior = posterior
        if prev_choice == 0:
            selected_choice, probs_act, beta_change, F, omega = action_selection(h, prior, prev_prior)
            outcomes, choice, pop_state = process(selected_choice, h, prev_outcomes, pop_state)  # outcomes ; float64[3]
                                                                                  # process에서 choice를 인코딩하는 부분을 추가한 이유는, 터졌을 때의 choice는 agent가 선택한 선택은 아니지만, 
                                                                                  # -1이라는 값으로 들어가 줘야하기 때문이다. (action_selection에서 agent가 선택한 값은 0이었을 것임)
                                                                                  # 이 값이 0 -> -1로 바뀌어야 다음 step에서 prev_choice != 0에 해당해서 추가 step을 거치지 않음.
            posterior = learning(outcomes, prior, h) # float64[2]
                                              # 보통 learning알고리즘엔 선택한 choice가 인자로 들어가는데,
                                              # 여기선 그 정보가 outcomes이 모두 포함하고 있어서 필요 없음. 
            
            prev_outcomes = outcomes
            prior = posterior
            efe_pol_whole.append(omega) 
            probs_act_whole.append(probs_act)
            posterior_whole.append(posterior)
            beta_change_res.append(beta_change)
            F_res.append(F)
        else:
            prev_outcomes = np.array([0, prev_outcomes[1], prev_outcomes[2]])
            efe_pol_whole.append(0) 
            probs_act_whole.append(np.zeros(2))
            posterior_whole.append(np.zeros(2))
            beta_change_res.append(0)
            F_res.append(0)

        prev_choice = choice
        choi_whole[ti] = prev_choice
        outc_whole[ti, :] = prev_outcomes

    return efe_pol_whole, probs_act_whole, posterior_whole, beta_change_res, F_res, choi_whole, outc_whole

def sim_fix(learning, action_selection, T, **kwargs):
    from environment import fixed_process_bart as gp
    class ProcessX:
        def __init__(self, params):
            self.params = params

        def __call__(self, *args):
            return gp(*args, **self.params)
    Ntrial = kwargs['Ntrial']
    nmax_pumps = kwargs['nmax_pumps']
    nmax_pumps_emp = kwargs['nmax_pumps_emp']
    process = ProcessX({'nmax_pumps': nmax_pumps})
    
    prior = np.zeros(2)   # only for the efe model
    prev_choice = 0 # CONTROL_NAMES = ["Pumping", "Stop and saving"(, "start")]
    prev_prior = prior
    prev_outcomes = np.zeros(3)

    posterior_whole = np.zeros((T, 2))
    choi_whole = np.zeros((T, 1))
    outc_whole = np.zeros((T, 3))
    denominator = int(T / Ntrial)
    
    efe_pol_whole = []
    probs_act_whole = []
    posterior_whole = []
    beta_change_res = []
    F_res = []
    for ti in range(T):
        t, h = divmod(ti, denominator)
        if h == 0:
            prev_choice = 0
            pop_state = 0 # process 인자에 들어가서 넣어주는 의미 없는 값
            if ti != 0:
                prev_prior = posterior
        if prev_choice == 0:
            selected_choice, probs_act, beta_change, F, omega = action_selection(h, prior, prev_prior)
            outcomes, choice, pop_state = process(selected_choice, h, prev_outcomes, pop_state)  # outcomes ; float64[3]
                                                                                  # process에서 choice를 인코딩하는 부분을 추가한 이유는, 터졌을 때의 choice는 agent가 선택한 선택은 아니지만, 
                                                                                  # -1이라는 값으로 들어가 줘야하기 때문이다. (action_selection에서 agent가 선택한 값은 0이었을 것임)
                                                                                  # 이 값이 0 -> -1로 바뀌어야 다음 step에서 prev_choice != 0에 해당해서 추가 step을 거치지 않음.
            posterior = learning(outcomes, prior, h) # float64[2]
                                              # 보통 learning알고리즘엔 선택한 choice가 인자로 들어가는데,
                                              # 여기선 그 정보가 outcomes이 모두 포함하고 있어서 필요 없음. 
            
            prev_outcomes = outcomes
            prior = posterior
            efe_pol_whole.append(omega) 
            probs_act_whole.append(probs_act)
            posterior_whole.append(posterior)
            beta_change_res.append(beta_change)
            F_res.append(F)
        else:
            prev_outcomes = np.array([0, prev_outcomes[1], prev_outcomes[2]])
            efe_pol_whole.append(0) 
            probs_act_whole.append(np.zeros(2))
            posterior_whole.append(np.zeros(2))
            beta_change_res.append(0)
            F_res.append(0)

        prev_choice = choice
        choi_whole[ti] = prev_choice
        outc_whole[ti, :] = prev_outcomes

    return efe_pol_whole, probs_act_whole, posterior_whole, beta_change_res, F_res, choi_whole, outc_whole
