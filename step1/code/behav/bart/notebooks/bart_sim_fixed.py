import os
import sys
import scipy.stats as stats
# load packages
import numpy as np
import pandas as pd
import time
import argparse
import warnings
warnings.filterwarnings("ignore")

'''
learning_algo_name = "learning_beta_update0decaysurpreg"
choice_algo_name = "efe_selection_gc_2"
Nsubj_batch = 3
Ntrial = 50
nmax_pumps = 20
T = 50
'''
parser = argparse.ArgumentParser(
    description="Calculate Pearson Correlation between original time series and behavioral signal")
parser.add_argument("-l", "--learning_algo", type=str, nargs=1, help="learning_min_Free", default='learning_min_Free')
parser.add_argument("-c", "--choice_algo",  type=str, nargs=1, help="efe_selection_X", default='efe_selection_X')
parser.add_argument("-t", "--ntrials", type=int, nargs=1, help="ntrials", default=50)
parser.add_argument("-p", "--nmax_pumps", type=int, nargs=1, help="n_max_pumps", default=25)
parser.add_argument("-n", "--nsubj", type=int, nargs=1, help="simulation data size", default=3)

args = parser.parse_args()
learning_algo_name = args.learning_algo[0]
choice_algo_name = args.choice_algo[0]
nmax_pumps = args.nmax_pumps[0]   # This task is guaranteed to blow up right here.
                                  # Simulation to see how many training steps it takes to learn this structure
Ntrial = args.ntrials[0]
Nsubj = args.nsubj[0]
file_path = os.path.dirname(os.path.abspath(__file__))
code_path = os.path.dirname(file_path)
sys.path.append(code_path)
sys.path.append(os.path.join(code_path, 'bandits')) 

root_path = os.path.dirname(os.path.dirname(os.path.dirname(code_path)))
print(root_path)

nmax_pumps_emp = np.maximum(nmax_pumps + 5, 20)
T = Ntrial * (nmax_pumps_emp + 1)

try:
    exec('from learning_algos import ' + learning_algo_name + ' as learning_algo')
except:
    exec('from learning_algos import ' + "_".join(learning_algo_name.split('_')[:3]) + ' as learning_algo')

if learning_algo_name.split('_')[-1] =='rev':
    from pomdp import sim_fix as simulator
    exec('from choice_algos import ' + "_".join(choice_algo_name.split('_')[:3]) + ' as choice_algo')
else:
    from pomdp_prev import sim_fix as simulator
    exec('from choice_algos_prev import ' + "_".join(choice_algo_name.split('_')[:3]) + ' as choice_algo')

# Learning algorithms
if learning_algo_name == "learning_beta_update0":
    ln = 'beUp0'
    field_l = []
elif learning_algo_name == "learning_beta_update0_rev":
    ln = 'beUp0r'
    field_l = []
elif learning_algo_name == "learning_beta_update0decaysurpreg":
    ln = 'beUp0dcsr'
    field_l = ['v']

# Choice algorithms
exec('from choice_algos import ' + "_".join(choice_algo_name.split('_')[:3]) + ' as choice_algo')
if choice_algo_name == "efe_selection_X_2":
    an = 'efeX2'
    field_c = ['beta0', 'ra']
elif choice_algo_name == "efe_selection_gc_2":
    an = 'efegc2'
    field_c = ['beta0', 'ra']
elif choice_algo_name == "efe_selection_X_0":
    an = 'efeX0'
    field_c = ['beta0']
elif choice_algo_name == "efe_selection_gc_0":
    an = 'efegc0'
    field_c = ['beta0']

elif choice_algo_name == "softmax_4par":
    an = 'sft4p'
    field_c = ['tau1', 'gam', 'eta1', 'phi1']
elif choice_algo_name == "softmax_ewmv":
    an = 'sftewmv'
    field_c = ['tau2', 'la', 'eta2', 'phi2', 'rp']

field_tot = field_c + field_l

np.random.seed(42)  
actual_param = {}
for fi in field_tot:
    if fi == 'gamma':
        tmp = np.random.uniform(1, 4, size=Nsubj)
    elif fi == 'beta0':    
        tmp = np.random.uniform(.1, .9, size=Nsubj) 
    elif fi == 'ra':    
        tmp = np.random.uniform(.01, 2.5, size=Nsubj)
    elif fi == 'v':
        tmp = np.random.uniform(0, .5, size=Nsubj)
    
    elif fi == 'tau1':    
        tmp = np.random.uniform(0, 3, size=Nsubj)
    elif fi == 'eta1':    
        tmp = np.random.uniform(0, .1, size=Nsubj)
    elif fi == 'gam':    
        tmp = np.random.uniform(0, 1, size=Nsubj)
    
    elif fi == 'tau2':
        tmp = np.random.uniform(.1, 2.6, size=Nsubj)
    elif fi == 'la':    
        tmp = np.random.uniform(1, 3, size=Nsubj)
    elif fi == 'rp':    
        tmp = np.random.uniform(-.5, .01, size=Nsubj)
    elif fi == 'eta2':    
        tmp = np.random.uniform(0, .1, size=Nsubj)
    
    else:
        tmp = np.random.uniform(0, 1, size=Nsubj)
    actual_param[fi] = tmp
actual_param = pd.DataFrame(actual_param)

class Learning:
    def __init__(self, params):
        self.params = params
    
    def __call__(self, *args):
        return learning_algo(*args, **self.params)

sim_dir = os.path.join(root_path, "results", "behav", "bart", "sims_fixed")
if not os.path.exists(sim_dir):
    os.makedirs(sim_dir)

start = time.time()

def Sim(params):
    kwargs = {}
    for fi in field_tot:
        kwargs[fi] = params[fi]
    kwargs['Ntrial'] = Ntrial
    kwargs['nmax_pumps'] = nmax_pumps
    kwargs['nmax_pumps_emp'] = nmax_pumps_emp

    kwargs['prior'] = np.ones((nmax_pumps_emp + 1, 2))

    learning = Learning(kwargs)
    ra = .7
    sig = .5
    carry = tuple([params[fi] for fi in field_c])
    if np.isin('beta0', field_c):   
        if (~np.isin('ra', field_c) and ~np.isin('sig', field_c)):  # _0
            carry = tuple([params[field_c[0]], ra, sig])
        elif ~np.isin('ra', field_c):                               # _1
                carry = tuple([params[field_c[0]], ra, params[field_c[1]]])
        elif ~np.isin('sig', field_c):                              # _2
            carry = tuple([params[fi] for fi in field_c] + [sig])
    else:
        carry = tuple([params[fi] for fi in field_c])

    sim = lambda carry: simulator(learning, lambda *args: 
            choice_algo(*args, *carry, nmax_pumps = nmax_pumps_emp), T, **kwargs)
    
    efe_pol_whole, probs_act_whole, posterior_whole, beta_change_res, F_res, choi_whole, outc_whole = sim(carry)

    return efe_pol_whole, probs_act_whole, posterior_whole, beta_change_res, F_res, choi_whole, outc_whole

results_post = np.zeros((T, 2, Nsubj))
results_choi = np.zeros((T, Nsubj))
results_outc = np.zeros((T, 3, Nsubj))

Ni = 20
variables = ['beta_change', 'F', 'probs_act', 'efe_pol', 'posterior', 'choice', 'outcome']
if an[:5] != 'efegc':
    variables= variables[2:]

for var in variables:
    if np.isin(var, ['beta_change']):
        globals()['results_{}'.format(var)] = np.zeros((T, Ni, Nsubj))
    elif np.isin(var, ['F', 'probs_act', 'efe_pol']):
        globals()['results_{}'.format(var)] = np.zeros((T, 2, Nsubj))
    elif np.isin(var, ['choice']):
        globals()['results_{}'.format(var)] = np.zeros((T, Nsubj))
    elif np.isin(var, ['posterior']):
        if learning_algo_name.split('_')[-1] =='rev':
            globals()['results_{}'.format(var)] = np.zeros((T, (nmax_pumps_emp + 1), 2, Nsubj))
        else:
            globals()['results_{}'.format(var)] = np.zeros((T, 2, Nsubj))
    else:
        globals()['results_{}'.format(var)] = np.zeros((T, 3, Nsubj))

for si in range(Nsubj):
    params = actual_param.iloc[si, :]
    efe_pol_tmp, probs_act_tmp, posterior_tmp, beta_change_tmp, F_tmp, choice_tmp, outcome_tmp = Sim(params)
    choice_tmp = choice_tmp.squeeze()
    
    for var in variables:
        if len(globals()['results_{}'.format(var)].shape) == 2:
            globals()['results_{}'.format(var)][:, si] = globals()['{}_tmp'.format(var)]
        elif len(globals()['results_{}'.format(var)].shape) == 3:
            globals()['results_{}'.format(var)][:, :, si] = globals()['{}_tmp'.format(var)]
        elif len(globals()['results_{}'.format(var)].shape) == 4:
            globals()['results_{}'.format(var)][:, :, :, si] = globals()['{}_tmp'.format(var)]

save_dict = {f"results_{v}": globals()[f"results_{v}"] for v in variables}
np.savez(os.path.join(sim_dir, f"sim_data_{ln}_{an}_nmp{nmax_pumps}_T{Ntrial}.npz"), 
                      actual_param=actual_param, **save_dict)

print(f"{time.time()-start:.4f} sec")