#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NOTEBOOK_DIR="${SCRIPT_DIR}/notebooks"

suffix=$1
ab=$2
core=$3

if [ $ab == 1 ]; then    # ab
    ln_list=("beta_update0decaysurp_ab" "beta_update0decaysurpreg_ab" "beta_update0_ab" "beta_update_ab" "beta_update0decay_ab" "beta_update0decayreg_ab")  
elif [ $ab == 2 ]; then  # a
    ln_list=("beta_update0decaysurp_a" "beta_update0decaysurpreg_a" "beta_update0_a" "beta_update_a" "beta_update0decay_a" "beta_update0decayreg_a")  
elif [ $ab == 3 ]; then  # b
    ln_list=("beta_update0decaysurp_b" "beta_update0decaysurpreg_b" "beta_update0_b" "beta_update_b" "beta_update0decay_b" "beta_update0decayreg_b")  
elif [ $ab == 4 ]; then  # -
    ln_list=("beta_update0decaysurp" "beta_update0decaysurpreg" "beta_update0" "beta_update" "beta_update0decay" "beta_update0decayreg")  
elif [ $ab == 5 ]; then  # 
    ln_list=("beta_update0decaysurp_a" "beta_update0decaysurpreg_a" "beta_update0_a" "beta_update_a" "beta_update0decay_a" "beta_update0decayreg_a" "beta_update0decaysurp" "beta_update0decaysurpreg" "beta_update0" "beta_update" "beta_update0decay" "beta_update0decayreg")
elif [ $ab == 6 ]; then  # 
    ln_list=("beta_update0decaysurp_ab" "beta_update0decaysurpreg_ab" "beta_update0_ab" "beta_update_ab" "beta_update0decay_ab" "beta_update0decayreg_ab" "beta_update0decaysurp" "beta_update0decaysurpreg" "beta_update0" "beta_update" "beta_update0decay" "beta_update0decayreg")
else
    ln_list=("phbeta_update_a" "phbeta_update" "beta_update0decaysurpreg_a" "beta_update0decaysurpreg" "beta_update0_a" "beta_update0")
fi
ln_list=("beta_update0decaysurp_a" "beta_update0decaysurp")
ln_list=("beta_update0decaysurpreg_a" "beta_update0decaysurpreg" "beta_update0decaysurp_a" "beta_update0decaysurp" "phbeta_update_a" "phbeta_update" "beta_update0_a" "beta_update0")
ln_list=("beta_update0decaysurpreg" "beta_update0" "beta_update0decayreg" "phbeta_update")
ln_list=("beta_update0decaysurpreg" "phbeta_update" "beta_update0")
ln_list=("beta_update0decaysurpreg" "beta_update0" "phbeta_update")
ln_list=("beta_update0decaysurpreg_a" "beta_update0_a" "phbeta_update_a")
ln_list=("beta_update0decaysurpreg" "beta_update0decaysurpreg_a")
#ln_list=("beta_update0decaysurpreg_a")

ist=("efe_selection_gc")
an_list=("softmax_4par" "softmax_ewmv")
an_list=("efe_selection_gcc")
an_list=("efe_selection_X")

for ln in ${ln_list[*]}; do
    for an in ${an_list[*]}; do
        for suff in $(seq 2 $suffix); do
        #array=($suffix)
        #for suff in ${array[@]}; do
        if [[ $an == "softmax_4par" ]]; then
            echo "Running for ln=${ln}, an=${an}"
            python "${NOTEBOOK_DIR}/bart_est.py" -l learning_${ln} -c ${an} -pr 0 -cp ${core}
        else
            echo "Running for ln=${ln}, an=${an}_${suff}"
            python "${NOTEBOOK_DIR}/bart_est.py" -l learning_${ln} -c ${an}_${suff} -pr 0 -cp ${core}
            #python "${NOTEBOOK_DIR}/bart_sim.py" -l learning_${ln} -c ${an}_${suff} -n 3 -t 60
            #python "${NOTEBOOK_DIR}/bart_est.py" -l learning_${ln} -c ${an}_${suff} -pr 1 -cp 20
        fi
        done
    done
done