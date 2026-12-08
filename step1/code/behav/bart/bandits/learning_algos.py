# methods for different learning rules
import numpy as np
import math 
import time
from functools import partial
import copy

__all__ = [
    'learning_beta_update'
]
def learning_beta_update0_rev(*args, **kwargs):
    h, outcomes, prior, choice = args
    posterior = prior.copy()
    if outcomes[0] == 0: # pop 
        posterior[h:, 1] = prior[h:, 1] + 1
    elif choice == 0:  # success
        #posterior[:h + 1, 0] = prior[:h + 1, 0] + 1
        posterior[h, 0] = prior[h, 0] + 1 
    return posterior

def learning_beta_update0(*args, **kwargs):  # for par4, ewmv model
    outcomes, prior, choice = args  # prior  (2, )   ; outcomes : 1=success, 0=fail
    
    a, b = prior[0], prior[1]
    
    if outcomes[0] == 0:
        posterior = np.array([a + outcomes[0], b + (1 - outcomes[0])])
    elif choice == 1:  # stop
        posterior = prior
    else:
        posterior = np.array([a + outcomes[0], b + (1 - outcomes[0])])
    return posterior

def learning_beta_update(*args, **kwargs):
    h, outcomes, prior, choice = args  # prior    # (2, )
    lr = kwargs['lr']
    posterior = prior.copy()
    if outcomes[0] == 0: # pop 
        posterior[h:, 1] = prior[h:, 1] + 1 * lr
    elif choice == 0:  # success
        posterior[h, 0] = prior[h, 0] + 1 * lr
    return posterior

def learning_beta_update0decay(*args, **kwargs):
    outcomes, prior, choice = args  # prior    # (2, )
    a0, b0 = kwargs['prior'][0], kwargs['prior'][1] 

    rho = kwargs['rho']
    #n_suc, n_tot = outcomes[1], outcomes[2]
    a, b = prior[0], prior[1]
    '''
    if outcomes[0] == 0:  # pop
        posterior = np.array([a * (1 - rho) + a0 * rho + outcomes[0], b * (1 - rho) + b0 * rho + (1 - outcomes[0])])
    elif choice == 1:  # stop
        posterior = np.array([a * (1 - rho) + a0 * rho, b * (1 - rho) + b0 * rho])
    else:  # suc
        posterior = np.array([a + outcomes[0], b + (1 - outcomes[0])])
    '''
    if choice == 1:  # stop
        posterior = prior
    else:  # pop or success after pump
        posterior = np.array([a * (1 - rho) + outcomes[0], b * (1 - rho) + (1 - outcomes[0])])
    
    return posterior

def learning_beta_update0decayreg(*args, **kwargs):
    outcomes, prior, choice = args  # prior    # (2, )
    a0, b0 = kwargs['prior'][0], kwargs['prior'][1] 

    rho = kwargs['rho']
    #n_suc, n_tot = outcomes[1], outcomes[2]
    a, b = prior[0], prior[1]
    '''
    if outcomes[0] == 0:
        posterior = np.array([a * (1 - rho) + a0 * rho + outcomes[0], b * (1 - rho) + b0 * rho + (1 - outcomes[0])])
    elif choice == 1:  # stop
        posterior = np.array([a * (1 - rho) + a0 * rho, b * (1 - rho) + b0 * rho])
    else:  # pop
        posterior = np.array([a + outcomes[0], b + (1 - outcomes[0])])
    '''
    if choice == 1:  # stop
        posterior = prior
    else:  # pop or success after pump
        posterior = np.array([a * (1 - rho) + a0 * rho + outcomes[0], b * (1 - rho) + b0 * rho + (1 - outcomes[0])])
    
    return posterior

def learning_beta_update0decay2(*args, **kwargs):
    outcomes, prior, choice = args  # prior    # (2, )
    a0, b0 = kwargs['prior'][0], kwargs['prior'][1] 

    lr = 1 # kwargs['lr']
    rho_a = kwargs['rho_a']
    rho_b = kwargs['rho_b']
    a, b = prior[0], prior[1]
    '''
    if outcomes[0] == 0:
        posterior = np.array([a * (1 - rho_a) + a0 * rho_a + outcomes[0] * lr, b * (1 - rho_b) + b0 * rho_b + (1 - outcomes[0]) * lr])
    elif choice == 1:  # stop
        posterior = np.array([a * (1 - rho_a) + a0 * rho_a, b * (1 - rho_b) + b0 * rho_b])
    else:
        posterior = np.array([a + outcomes[0] * lr, b + (1 - outcomes[0]) * lr])
    '''
    if choice == 1:  # stop
        posterior = prior
    else:  # pop or success after pump
        posterior = np.array([a * (1 - rho_a) + a0 * rho_a + outcomes[0] * lr, b * (1 - rho_b) + b0 * rho_b + (1 - outcomes[0]) * lr])
    
    return posterior

def learning_beta_update0decaysurp(*args, **kwargs):
    # Liakoni et al, 2021. Bayes factor surprise
    h, outcomes, prior, choice = args  # prior    # (2, )
    posterior = prior.copy()

    v = kwargs['v']
    if outcomes[0] == 0:  # pop
        tmp = prior[h, 1] / (prior[h, 0] + prior[h, 1])
    else:   # success
        tmp = prior[h, 0] / (prior[h, 0] + prior[h, 1])
    PS = -np.log(tmp)
    if v == 1:
        v = v - np.finfo(float).eps 
    m = v / (1 - v)
    rho = m * PS / (1 + m * PS)
    
    if choice == 1:  # stop
        posterior = prior
    else:  # pop or success after pump
        if outcomes[0] == 0: # pop 
            posterior[h:, 1] = prior[h:, 1] * (1 - rho) + 1
            posterior[h:, 0] = prior[h:, 0] * (1 - rho)
        elif choice == 0:  # success
            posterior[h, 0] = prior[h, 0] * (1 - rho) + 1
            posterior[h, 1] = prior[h, 1] * (1 - rho)
            
    return posterior

def learning_beta_update0decaysurpreg(*args, **kwargs):
    h, outcomes, prior, choice = args  # prior    # (2, )
    posterior = prior.copy()
    v = kwargs['v']
    if outcomes[0] == 0:
        tmp = prior[:, 1] / (prior[:, 0] + prior[:, 1]) #prior[h, 1] / (prior[h, 0] + prior[h, 1])
    else:
        tmp = prior[:, 0] / (prior[:, 0] + prior[:, 1]) #prior[h, 0] / (prior[h, 0] + prior[h, 1])
    PS = -np.log(tmp)

    v = np.minimum(1 - np.finfo(float).eps, v)
    m = v / (1 - v)
    rho = m * PS / (1 + m * PS)
      
    if outcomes[0] == 0: # pop 
        posterior[h:, 0] = prior[h:, 0] * (1 - rho[h]) + 1 * rho[h]
        posterior[h:, 1] = prior[h:, 1] * (1 - rho[h]) + 1 * rho[h] + 1 
        
    elif choice == 0:  # success
        posterior[h, 0] = prior[h, 0] * (1 - rho[h]) + 1 * rho[h] + 1 
        posterior[h, 1] = prior[h, 1] * (1 - rho[h]) + 1 * rho[h] 
        
        #posterior[:h, 0] = prior[:h, 0] * (1 - rho[:h]) + 1 * rho[:h] + 1
        #posterior[h + 1:, 0] = prior[h + 1:, 0] * (1 - rho[h]) + 1 * rho[h] 
        #posterior[:h, 1] = prior[:h, 1] * (1 - rho[:h]) + 1 * rho[:h]
        #posterior[h + 1:, 1] = prior[h + 1:, 1] * (1 - rho[h]) + 1 * rho[h]
            
    return posterior

def learning_phbeta_update(*args, **kwargs):
    h, outcomes, prior, choice, delta = args  # prior    # (2, )
    posterior = prior.copy()
    v = kwargs['sal']
    if outcomes[0] == 0:
        tmp = prior[:, 1] / (prior[:, 0] + prior[:, 1]) #prior[h, 1] / (prior[h, 0] + prior[h, 1])
    else:
        tmp = prior[:, 0] / (prior[:, 0] + prior[:, 1]) #prior[h, 0] / (prior[h, 0] + prior[h, 1])
    PS = -np.log(tmp)
    
    m = v / (1 - v)
    sal = m * PS / (1 + m * PS)
    lr = delta * sal # * 10 
    
    if outcomes[0] == 0: # pop 
        posterior[h:, 1] = prior[h:, 1] + 1 * lr[h]
    elif choice == 0:  # success
        posterior[h, 0] = prior[h, 0] + 1 * lr[h]
        #posterior[:h, 0] = prior[:h, 0] + 1 * lr[:h]
         
    return (1 - tmp, posterior)

def learning_phbeta_decaysurp(*args, **kwargs):  
    h, outcomes, prior, choice, delta = args  # prior    # (2, )
    posterior = prior.copy()
    sal = kwargs['sal']
    v = kwargs['v']
    if outcomes[0] == 0:
        tmp = prior[:, 1] / (prior[:, 0] + prior[:, 1]) #prior[h, 1] / (prior[h, 0] + prior[h, 1])
    else:
        tmp = prior[:, 0] / (prior[:, 0] + prior[:, 1]) #prior[h, 0] / (prior[h, 0] + prior[h, 1])
    PS = -np.log(tmp)

    m = sal / (1 - sal)
    sal = m * PS / (1 + m * PS)
    lr = delta * sal #* 10

    m = v / (1 - v)
    rho = m * PS / (1 + m * PS)

    if choice == 1:  # stop
        posterior = prior
    else:  # pop or success after pump
        if outcomes[0] == 0: # pop 
            posterior[h:, 0] = prior[h:, 0] * (1 - rho[h]) + 1 * rho[h]
            posterior[h:, 1] = prior[h:, 1] * (1 - rho[h]) + 1 * rho[h] + 1 * lr[h]
            
        elif choice == 0:  # success
            posterior[h, 0] = prior[h, 0] * (1 - rho[h]) + 1 * rho[h] + 1 * lr[h]
            posterior[h, 1] = prior[h, 1] * (1 - rho[h]) + 1 * rho[h] 

            #posterior[:h, 0] = prior[:h, 0] * (1 - rho[h]) + 1 * rho[h] + 1 * lr[:h]
            #posterior[h + 1:, 0] = prior[h + 1:, 0] * (1 - rho[h]) + 1 * rho[h] 

            #posterior[:h, 1] = prior[:h, 1] * (1 - rho[h]) + 1 * rho[h]
            #posterior[h + 1:, 1] = prior[h + 1:, 1] * (1 - rho[h]) + 1 * rho[h]

    return (1 - tmp, posterior)

def learning_phbeta_decaysurp1(*args, **kwargs):
    h, outcomes, prior, choice, delta = args  # prior    # (2, )
    posterior = prior.copy()
    sal = kwargs['sal']
    #v = kwargs['v']
    if outcomes[0] == 0:
        tmp = prior[:, 1] / (prior[:, 0] + prior[:, 1]) #prior[h, 1] / (prior[h, 0] + prior[h, 1])
    else:
        tmp = prior[:, 0] / (prior[:, 0] + prior[:, 1]) #prior[h, 0] / (prior[h, 0] + prior[h, 1])
    PS = -np.log(tmp)

    m = sal / (1 - sal)
    sal = m * PS / (1 + m * PS)
    lr = delta * sal #* 10

    m = 1.6 #v / (1 - v)
    rho = m * PS / (1 + m * PS)

    if choice == 1:  # stop
        posterior = prior
    else:  # pop or success after pump
        if outcomes[0] == 0: # pop 
            posterior[h:, 0] = prior[h:, 0] * (1 - rho[h]) + 1 * rho[h]
            posterior[h:, 1] = prior[h:, 1] * (1 - rho[h]) + 1 * rho[h] + 1 * lr[h]
            
        elif choice == 0:  # success
            posterior[h, 0] = prior[h, 0] * (1 - rho[h]) + 1 * rho[h] + 1 * lr[h]
            posterior[h, 1] = prior[h, 1] * (1 - rho[h]) + 1 * rho[h] 

            #posterior[:h, 0] = prior[:h, 0] * (1 - rho[h]) + 1 * rho[h] + 1 * lr[:h]
            #posterior[h + 1:, 0] = prior[h + 1:, 0] * (1 - rho[h]) + 1 * rho[h] 

            #posterior[:h, 1] = prior[:h, 1] * (1 - rho[h]) + 1 * rho[h]
            #posterior[h + 1:, 1] = prior[h + 1:, 1] * (1 - rho[h]) + 1 * rho[h]

    return (1 - tmp, posterior)
