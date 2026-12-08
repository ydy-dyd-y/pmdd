import numpy as np
from spm_nlsi_Newton import spm_nlsi_Newton

def Est(DCM, L_fun):
    pE = {}
    pC = []
    prior_variance = 1 / 5
    for field in DCM['field']:
        if field == 'ra':
            pE[field] = -1         # prior mean ≈ 1.14
            pC.append(prior_variance)    
        else:
            pE[field] = 0 # np.log(0.5 / (1 - 0.5))
            pC.append(prior_variance)
        
    pC = np.diag(np.array(pC)) 
    
    # Model specification
    M = {}
    M['pE'] = pE
    M['pC'] = pC
    M['L'] = lambda P, M, Y, U: L_fun(P, M, Y, U)
    # Variational Laplace
    Ep, Cp, F = spm_nlsi_Newton(M, DCM['Y'], DCM['U'])
    # Store results
    DCM['M'] = M
    DCM['Ep'] = Ep
    DCM['Cp'] = Cp
    DCM['F'] = F
    return DCM
