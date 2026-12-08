#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NOTEBOOK_DIR="${SCRIPT_DIR}/notebooks"

suffix=$1
ab=$2
core=$3
pr=$4   # 2는 이전에 연구실에서 모았던 bart 데이터임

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
ln_list=("phbeta_update" "beta_update0" "beta_update0decayreg")
ln_list=("phbeta_update")
ln_list=("beta_update0decaysurpreg" "beta_update0" "phbeta_update" "beta_update0decayreg")
ln_list=("beta_update0" "beta_update0decaysurpreg" "beta_update0decayreg")
ln_list=("beta_update0decaysurpreg")

an_list=("efe_selection_gcc" "efe_selection_X")
an_list=("efe_selection_gcc")
an_list=("softmax_ewmv" "softmax_4par")
an_list=("efe_selection_X")
an_list=("efe_selection_gc") 

for ln in ${ln_list[*]}; do
    for an in ${an_list[*]}; do
        if [[ $an == softmax* ]]; then
            if [[ $pr == 1 ]]; then
                echo "python "${NOTEBOOK_DIR}/bart_sim.py" -l learning_${ln} -c ${an} -n 3 -p 20 -t 50"
                python "${NOTEBOOK_DIR}/bart_sim.py" -l learning_${ln} -c ${an} -n 3 -p 20 -t 50  # 3 (batch) -> 500
            fi
            echo "python "${NOTEBOOK_DIR}/bart_est.py" -l learning_${ln} -c ${an} -p 20 -pr ${pr} -cp ${core}"
            python "${NOTEBOOK_DIR}/bart_est.py" -l learning_${ln} -c ${an} -p 20 -pr ${pr} -cp ${core}
        else
            #for suff in $(seq 3 $suffix); do
            array=($suffix)
            for suff in ${array[@]}; do
                if [[ $pr == 1 ]]; then
                    echo "python "${NOTEBOOK_DIR}/bart_sim.py" -l learning_${ln} -c ${an}_${suff} -n 3 -p 20 -t 50"
                    python "${NOTEBOOK_DIR}/bart_sim.py" -l learning_${ln} -c ${an}_${suff} -n 3 -p 20 -t 50  # 3 (batch) -> 500
                fi
                echo "python "${NOTEBOOK_DIR}/bart_est.py" -l learning_${ln} -c ${an}_${suff} -p 20 -pr ${pr} -cp ${core}"
                python "${NOTEBOOK_DIR}/bart_est.py" -l learning_${ln} -c ${an}_${suff} -p 20 -pr ${pr} -cp ${core}
            done
        fi
    done
done

