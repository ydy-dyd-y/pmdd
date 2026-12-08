import numpy as np

def learning_beta_update0_rev(*args, **kwargs):
    h, outcomes, prior, choice = args
    posterior = prior.copy()
    if outcomes[0] == 0: # pop 
        posterior[h:, 1] = prior[h:, 1] + 1
    elif choice == 0:  # success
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

def learning_beta_update0decaysurpreg(*args, **kwargs):
    h, outcomes, prior, choice = args  # prior    # (2, )
    posterior = prior.copy()
    v = kwargs['v']
    if outcomes == 0:
        tmp = prior[:, 1] / (prior[:, 0] + prior[:, 1]) #prior[h, 1] / (prior[h, 0] + prior[h, 1])
    else:
        tmp = prior[:, 0] / (prior[:, 0] + prior[:, 1]) #prior[h, 0] / (prior[h, 0] + prior[h, 1])
    PS = -np.log(tmp)

    v = np.minimum(1 - np.finfo(float).eps, v)
    m = v / (1 - v)
    rho = m * PS / (1 + m * PS)
      
    if outcomes == 0: # pop 
        posterior[h:, 0] = prior[h:, 0] * (1 - rho[h]) + 1 * rho[h]
        posterior[h:, 1] = prior[h:, 1] * (1 - rho[h]) + 1 * rho[h] + 1 
        
    elif choice == 0:  # success
        posterior[h, 0] = prior[h, 0] * (1 - rho[h]) + 1 * rho[h] + 1 
        posterior[h, 1] = prior[h, 1] * (1 - rho[h]) + 1 * rho[h] 
        
    return posterior
