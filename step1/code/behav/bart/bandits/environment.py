# methods for generative processes
import numpy as np
from numpy import random
#np.random.seed(12356)

__all__ = [
    'generative_process_bart'
]

def generative_process_bart(choice, h, prev_outcomes, pop_state, **kwargs):
    # BART에선 GP를 구성하는데 몇번째 trial인지는 중요하지 않음. 
    # 대신 몇번째 step인지는 중요한데, 그 step 횟수를 포함시켜서 state space를 구성했기 때문에
    # 따로 인자로 받을 필요는 없게됨. 
    if h == 0:
        nmax_pumps = kwargs['nmax_pumps']   
        p_burst = np.zeros(nmax_pumps)
        for i in range(nmax_pumps):
            p_burst_tmp = (1 / (nmax_pumps - i + 1))
            p_burst[i] = p_burst_tmp
        p_burst = p_burst / p_burst.sum()

        pop_state = random.choice(a = np.arange(nmax_pumps), p = p_burst)

    #print(np.array([p_burst, 1 - p_burst]), ' : ', new_states)
    if choice == 0:  # 펌프
        if pop_state == h:  # 펌프 -> 터짐
            outcomes = [0, prev_outcomes[1], prev_outcomes[2] + 1]
            choice = -1
        elif pop_state > h:  # 펌프 -> 안터짐
            outcomes = [1, prev_outcomes[1] + 1, prev_outcomes[2] + 1]
        outcomes = np.array(outcomes)
    else:    # stop
        outcomes = prev_outcomes
    return outcomes, choice, pop_state #shape이 (3, )

def fixed_process_bart(choice, h, prev_outcomes, pop_state, nmax_pumps):
    pop_state = nmax_pumps
    if choice == 0:  # 펌프
        if pop_state == h:  # 펌프 -> 터짐
            outcomes = [0, prev_outcomes[1], prev_outcomes[2] + 1]
            choice = -1
        elif pop_state > h:  # 펌프 -> 안터짐
            outcomes = [1, prev_outcomes[1] + 1, prev_outcomes[2] + 1]
        outcomes = np.array(outcomes)
    else:    # stop
        outcomes = prev_outcomes
    return outcomes, choice, pop_state #shape이 (3, )
    
 