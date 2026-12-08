%% compare model evidence
clc
clear
close all

code_path = fileparts(pwd);
root_path = fileparts(code_path);
est_path = fullfile(root_path, 'results', 'behav', 'bart', 'est');
nmp = 20;

addpath(genpath(fullfile(root_path, 'tools', 'spm12')))

%%
l_names = {'beUp0', 'beUp0dcsr'};
lname = l_names;

aname = {'efegc2', 'efeX2', 'sft4p', 'sft4pewmv'};
best_model_per_action = {'bart_beUp0dcsr_efegc2_nmp20.csv', 'bart_beUp0dcsr_efeX2_nmp20.csv', 'bart_beUp0_sft4p_nmp20.csv', 'bart_beUp0_sftewmv_nmp20.csv'};
ml = {'efegc', 'efeX', 'Par4', 'EWMV'};

F = []; model_names = {}; ii = 1;
for ai = 1:numel(best_model_per_action)
    file_name = best_model_per_action{ai};
    M1 = readtable(fullfile(est_path, file_name));
    F1 = M1.F;
    subIdx1 = M1.IDX;
    [~, subord] = sort(subIdx1);
    F1 = F1(subord);
    F = [F F1];
    model_name_tmp = extractBetween(string(file_name), 'bart_', ['_nmp', num2str(nmp)]); 
    ln_tmp = extractBefore(model_name_tmp, '_');
    idx = find(strcmp(lname, ln_tmp));
    ln_tmp = l_names{idx};
    an_tmp = extractAfter(model_name_tmp, '_');
    
    name_tmp = [char(ln_tmp), ' + ', char(an_tmp)];
    model_names{ii} = name_tmp;
    ii = ii + 1;
end
[~, ~, ~, pxp, ~] = spm_BMS(F(1:end, :));
% plotting figure
f1 = figure; bar(pxp); ylabel('PXP');
pxp
xticks(1:numel(model_names));
xticklabels(ml);

clear set
set(gcf, 'color', 'w')
set(gcf, 'Position', [1184 179 717 373])

exportgraphics(f1, fullfile(root_path, 'results', 'Figures', 'Figure4A.pdf'))