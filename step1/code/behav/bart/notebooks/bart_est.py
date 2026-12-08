import os
import sys
import numpy as np
import time
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
from multiprocessing import Pool
import shutil

import argparse
parser = argparse.ArgumentParser()
parser.add_argument("-l", "--learning_algo", type=str, nargs=1, help="learning_beta_update0decaysurpreg", default='learning_beta_update0decaysurpreg')
parser.add_argument("-c", "--choice_algo",  type=str, nargs=1, help="efe_selection_X", default='efe_selection_X')
parser.add_argument("-pr", "--dataset", type=int, nargs=1, help="parameter recovery", default=0)
parser.add_argument("-cp", "--cpu", type=int, nargs=1, help="number of core to be used", default=40)

args = parser.parse_args()
learning_algo_name = args.learning_algo[0]
choice_algo_name = args.choice_algo[0]
pr = args.dataset[0]
cpu = args.cpu[0]
'''
learning_algo_name = "learning_beta_update0decaysurpreg"
choice_algo_name = 'efe_selection_X_2'
pr = 4
cpu = 0
'''

if pr == 1:
    print("parameter recovery")
file_path = os.path.dirname(os.path.abspath(__file__))
code_path = os.path.dirname(file_path)
sys.path.append(code_path)
sys.path.append(os.path.join(code_path, 'bandits')) # need for bandits module

root_path = os.path.dirname(os.path.dirname(os.path.dirname(code_path)))
print(root_path)  

try:
    exec('from learning_algos import ' + learning_algo_name + ' as learning_algo')
except:
    exec('from learning_algos import ' + "_".join(learning_algo_name.split('_')[:3]) + ' as learning_algo')

if choice_algo_name.split('_')[0] =='softmax':
    from pomdp_par4 import est_X as estimator
    print("pomdp_sft")
else:
    from pomdp import est_X as estimator
    print("pomdp_efe")
   
from run_ests_X import Est
from spm_nlsi_Newton import spm_unvec

# Learning algorithms
if learning_algo_name == "learning_beta_update0":
    ln = 'beUp0'
    field_l = []
elif learning_algo_name == "learning_beta_update":
    ln = 'beUp'
    field_l = ['lr']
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
print('learning algo : {}, choice algo : {}'.format(ln, "_".join(choice_algo_name.split('_')[:3])))

if pr == 1:
    data_path = os.path.join(root_path, "data", "behav", "bart", 'bart_preproc_data.csv')  
    nmax_pumps = 20

    data = pd.read_csv(data_path)  # (T x Nsubj, ['ID', 'npumps', 'pop'])
    nmax_pumps_emp = nmax_pumps
    data_path = os.path.join(root_path, "results", "behav", "bart", "sims", 
                                        f"sim_data_{ln}_{an}_nmp{nmax_pumps}.npz")
    data = np.load(data_path, encoding='ASCII', allow_pickle=True)
    result_choi = data['results_choice']  # (T, Nsubj)
    actual_param = data['actual_param']  # (Nsubj, parameter_num)
    Nsubj = actual_param.shape[0]
    Ntrial = int(result_choi.shape[0] / (nmax_pumps_emp + 1))

    outcomes_whole = data['results_outcome'] # (T, 3, Nsubj)
    outcomes_whole = np.moveaxis(outcomes_whole, 2, 0) # (Nsubj, T, 3)
    choices_whole = result_choi.T
elif pr == 0:
    data_path = os.path.join(root_path, "data", "behav", "bart", 'bart_preproc_data.csv')
    nmax_pumps = 20
    data = pd.read_csv(data_path) 
    nmax_pumps_emp = nmax_pumps

    subjID_list = data['ID'].unique()
    Nsubj = subjID_list.shape[0]
    Ntrial = int(data.shape[0] / Nsubj)
    print('Number of subjects and trials : ', Nsubj, Ntrial)
    print('Max number of pumps : ', data['npumps'].max())
    outcomes_whole = np.zeros((Nsubj, Ntrial * (nmax_pumps_emp + 1), 3))
    choices_whole = np.zeros((Nsubj, Ntrial * (nmax_pumps_emp + 1)))
    for si in range(Nsubj):
        npumps = data.loc[data['ID'] == subjID_list[si]]['npumps'].to_numpy()
        pop = data.loc[data['ID'] == subjID_list[si]]['pop'].to_numpy()  # (Ntrial, )
        outcomes = np.ones((Ntrial * (nmax_pumps_emp + 1), 3))
        choices = np.zeros((Ntrial * (nmax_pumps_emp + 1)), dtype=np.int64) # 0: pump (default), 1: stop
        for ti in range(Ntrial):
            start_idx = int(ti * (nmax_pumps_emp + 1))
            end_idx = int(start_idx + npumps[ti] + 1)
            if ti == 0:
                outcomes[:end_idx, 1] = np.arange(npumps[ti] + 1)
                outcomes[:end_idx, 2] = np.arange(npumps[ti] + 1)
            else:
                outcomes[start_idx:end_idx, 1] = np.arange(outcomes[:start_idx, 1].max(), outcomes[:start_idx, 1].max() + npumps[ti] + 1)
                outcomes[start_idx:end_idx, 2] = np.arange(outcomes[:start_idx, 2].max(), outcomes[:start_idx, 2].max() + npumps[ti] + 1)
            if (pop[ti] == True):
                outcomes[end_idx - 1, 1] = outcomes[end_idx - 1, 1] - 1
                choices[end_idx - 1:(nmax_pumps_emp + 1) * (ti + 1)] = -1 # pump and pop
            else:
                choices[end_idx - 1:(nmax_pumps_emp + 1) * (ti + 1)] = 1 # stop choice 
            outcomes[end_idx - 1:(nmax_pumps_emp + 1) * (ti + 1), 0] = 0
        outcomes_whole[si, :, :] = outcomes
        choices_whole[si, :] = choices

class Learning:
    def __init__(self, params):
        self.params = params
    
    def __call__(self, *args):
        return learning_algo(*args, **self.params)

start = time.time()

def spm_mdp_L(P, M, Y, U):
    if type(P) != dict:
        P = spm_unvec(P, M['pE'])
    MDP = {}
    for fi in M['pE']:
        tmp = 1 / (1 + np.exp(-P[fi]))
        if fi == 'beta0':
            MDP[fi] = tmp * 3 + 1
        elif fi == 'ra':
            MDP[fi] = 1 + np.exp(P[fi] / 4)  
        elif fi == 'v':
            MDP[fi] = tmp * 0.8
        
        elif fi == 'tau1':
            MDP[fi] = tmp * 3
        elif fi == 'eta1':
            MDP[fi] = tmp * .1
        elif fi == 'gam':
            MDP[fi] = tmp

        elif fi == 'tau2':
            MDP[fi] = tmp * 2.5 + .1
        elif fi == 'la':    
            MDP[fi] = tmp * 2 + 1
        elif fi == 'rp':
            MDP[fi] = tmp * 0.51 - 0.5
        elif fi == 'phi2':
            MDP[fi] = tmp 
        elif fi == 'eta2':    
            MDP[fi] = tmp * .1
        
        else:
            MDP[fi] = tmp

    MDP['choices'] = Y
    MDP['outcomes'] = U
    MDP['nmax_pumps_emp'] = nmax_pumps_emp
    MDP['Ntrial'] = Ntrial
    MDP['prior'] = np.ones((nmax_pumps_emp + 1, 2))

    learning = Learning(MDP)
    ra = 1
    sig = .5
    if np.isin('beta0', field_c):   
        if (~np.isin('ra', field_c) and ~np.isin('sig', field_c)):  # _0
            carry = tuple([MDP[field_c[0]], ra, sig])
        elif ~np.isin('ra', field_c):                               # _1
                carry = tuple([MDP[field_c[0]], ra, MDP[field_c[1]]])
        elif ~np.isin('sig', field_c):                              # _2
            carry = tuple([MDP[fi] for fi in field_c] + [sig])
    else:
        carry = tuple([MDP[fi] for fi in field_c])

    est = lambda carry: estimator(learning, lambda *args: 
        choice_algo(*args, *carry, nmax_pumps = nmax_pumps_emp), **MDP)

    _, probs_act, _, _, _, _ = est(carry)

    L = 0
    Y_rs = np.reshape(Y, [Ntrial, (nmax_pumps_emp + 1)])
    probs_act_rs = np.reshape(probs_act, [Ntrial, (nmax_pumps_emp + 1), 2])
    for ti, y in enumerate(Y_rs): 
        hi = int(np.where(y)[0][0])
        last_choice = int(y[hi]) # 1 : stop, -1: pump and pop
        for h in range(hi):
            p = probs_act_rs[ti, h, 0]
            if p < np.finfo(float).eps:
                p = np.finfo(float).eps
            L += np.log(p)
        if last_choice == 1: # stop
            p = probs_act_rs[ti, hi, 1]
        elif last_choice == -1: # pump and pop
            p = probs_act_rs[ti, hi, 0]
        if p < np.finfo(float).eps:
            p = np.finfo(float).eps
        L += np.log(p)
    return L

def est_func(si, file_name):
    choice_sim = np.squeeze(choices_whole[si])
    outcome_sim = np.squeeze(outcomes_whole[si])
    DCM = {'Y':choice_sim, 'U':outcome_sim, 'field': field_tot}
    DCM = Est(DCM, spm_mdp_L)
    Ep = DCM['Ep']  # posterior means of estimated paramters
    for fi in DCM['field']:
        tmp = (1 / (1 + np.exp(-Ep[fi])))
        if fi == 'beta0':
            Ep[fi] = tmp * 3 + 1
        elif fi == 'ra':
            Ep[fi] = 1 + np.exp(Ep[fi] / 4)
        elif fi == 'v':
            Ep[fi] = tmp * 0.8

        elif fi == 'tau1':
            Ep[fi] = tmp * 3
        elif fi == 'eta1':
            Ep[fi] = tmp * .1
        elif fi == 'gam':
            Ep[fi] = tmp
        
        elif fi == 'tau2':
            Ep[fi] = tmp * 2.5 + .1
        elif fi == 'la':
            Ep[fi] = tmp * 2 + 1
        elif fi == 'rp':
            Ep[fi] = tmp * 0.51 - 0.5
        elif fi == 'phi2':
            Ep[fi] = tmp
        elif fi == 'eta2':
            Ep[fi] = tmp * .1
        
        else:
            Ep[fi] = tmp
           
    Ep['IDX'] = si
    Ep['F'] = DCM['F']
    print(Ep)
    Ep_df = pd.DataFrame(Ep, index=([0]))
    if pr == 1:
        actual_param_tmp = pd.DataFrame(np.expand_dims(actual_param[si, :], axis = 0), 
                        columns = ['act_' + fi for fi in DCM['field']], index=([0]))
        Ep_df = pd.concat([Ep_df, actual_param_tmp], axis = 1)
    Ep_df.to_csv(file_name, mode='a', header=False, index=False)      
    MDP = Ep
    MDP['choices'] = choice_sim
    MDP['outcomes'] = outcome_sim
    MDP['nmax_pumps_emp'] = nmax_pumps_emp
    MDP['Ntrial'] = Ntrial
    MDP['prior'] = np.ones((nmax_pumps_emp + 1, 2))
    
    learning = Learning(MDP)
    ra = 1
    sig = .5
    if np.isin('beta0', field_c):   
        if (~np.isin('ra', field_c) and ~np.isin('sig', field_c)):  # _0
            carry = tuple([MDP[field_c[0]], ra, sig])
        elif ~np.isin('ra', field_c):                               # _1
                carry = tuple([MDP[field_c[0]], ra, MDP[field_c[1]]])
        elif ~np.isin('sig', field_c):                              # _2
            carry = tuple([MDP[fi] for fi in field_c] + [sig])
    else:
        carry = tuple([MDP[fi] for fi in field_c])
        
    est = lambda carry: estimator(learning, lambda *args: 
            choice_algo(*args, *carry, nmax_pumps = nmax_pumps_emp), **MDP)
    
    efe_pol, probs_act, posterior, beta_change_res, F_res, gi_res = est(carry)
    variables = ['efe_pol', 'probs_act', 'posterior', 'beta_change_res', 'F_res', 'gi_res']
    scope = {**globals(), **locals()}
    save_dict = {v: scope[v] for v in variables}
    if pr == 1:
        np.savez(os.path.join(est_path, f"pr_GAP_{ln}_{an}_nmp{nmax_pumps}", 
                              f"sub{'{0:03d}'.format(si)}.npz"), **save_dict)
    else:
        np.savez(os.path.join(est_path, f"GAP_{ln}_{an}_nmp{nmax_pumps}", 
                              f"sub{'{0:03d}'.format(si)}.npz"), **save_dict)
    return Ep

est_path = os.path.join(root_path, "results", "behav", "bart", "est")
if not os.path.exists(est_path):
    os.makedirs(est_path)

if pr == 1:
    file_name = os.path.join(est_path, f"pr_bart_{ln}_{an}_nmp{nmax_pumps}.csv")
    directory = os.path.join(est_path, f"pr_GAP_{ln}_{an}_nmp{nmax_pumps}")
else:
    file_name = os.path.join(est_path, f"bart_{ln}_{an}_nmp{nmax_pumps}.csv")
    directory = os.path.join(est_path, f"GAP_{ln}_{an}_nmp{nmax_pumps}")

if os.path.exists(directory):
    shutil.rmtree(directory)

os.makedirs(directory)

def est_func_star(args):
    return est_func(*args)
if cpu != 0:
    if os.path.isfile(file_name) == True:
        print('The file already exists. Deleting it.')
        os.remove(file_name)

if pr == 1:
    column_label = field_tot + ['IDX', 'F'] + ['act_' + fi for fi in field_tot]
else:
    column_label = field_tot + ['IDX', 'F']

save_df = pd.DataFrame(np.zeros((1, len(column_label))), columns = column_label)
save_df.to_csv(file_name, index=False)
if cpu == 0:
    for si in range(Nsubj):
        est_func(si, file_name)
else:
    maps = list()
    for si in range(Nsubj):
        maps.append((si, file_name))
    pool = Pool(cpu)
    pool.map(est_func_star, maps)

print(f"{time.time()-start:.4f} sec")