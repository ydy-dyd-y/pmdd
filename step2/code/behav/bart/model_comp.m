%% compare model evidence
clc
clear
close all

code_path = fileparts(pwd);
root_path = fileparts(fileparts(code_path));
est_path = fullfile(root_path, 'results', 'behav', 'bart', 'est');

% addpath(genpath(fullfile(root_path, 'tools', 'spm12')))
addpath(genpath('/home/users/dayoung/Tool_box/spm12'))
%% parameter initializing
aname = {'efeX1', 'efegc1', 'efeX2', 'efegc2', 'efeX3', 'efegc3'};
aname = {'efegc2', 'efegc3'};
aname = {'efegc1', 'efegc2', 'efegc3'};
aname = {'efeX2', 'efegc2', 'efegcc2', 'sft4p'}; %, 'sft5p'};
aname = {'efeX2', 'efegcc2', 'efeX3', 'efegcc3'};

Model_label = cell({});
lname = {'beUp0', 'beUp', 'beUp0dc', 'beUp0dc2', 'beUp0a', 'beUpa', 'beUp0dca', 'beUp0dc2a', 'beUp0b', 'beUpb', 'beUp0dcb', 'beUp0dc2b', 'beUp0ab', 'beUpab', 'beUp0dcab', 'beUp0dc2ab'};
lname = {'beUp0dcab', 'beUp0dc2ab'};
lname = {'beUp0', 'beUp', 'beUp0dc', 'beUp0dc2', ...
    'beUp0a', 'beUpa', 'beUp0dca', 'beUp0dc2a', ...
    'beUp0b', 'beUpb', 'beUp0dcb', 'beUp0dc2b', ...
    'beUp0ab', 'beUpab', 'beUp0dcab', 'beUp0dc2ab'};
lname = {'beUp0', 'beUp', 'beUp0dc', 'beUp0dcr', 'beUp0dcs', 'beUp0dcsr', ...
        'beUp0a', 'beUpa', 'beUp0dca', 'beUp0dcra', 'beUp0dcsa', 'beUp0dcsra', ...
        'beUp0b', 'beUpb', 'beUp0dcb', 'beUp0dcrb', 'beUp0dcsb', 'beUp0dcsrb', ...
        'beUp0ab', 'beUpab', 'beUp0dcab', 'beUp0dcrab', 'beUp0dcsab', 'beUp0dcsrab'};

lname = {'beUp0dcsr', 'beUp0dcsra'};

l_names = lname;

f1 = figure;
family = struct();
family.infer = 'RFX'; % Inference type: 'RFX' or 'FFX'
family.partition = []; % Partition: model-to-family mapping
family.names = lname;
F = [];
for ai = 1:numel(aname)
    for li = 1:numel(lname)
        file_name = ['bart_', lname{li}, '_', aname{ai}, '.csv'];
        M1 = readtable(fullfile(est_path, file_name));
        F1 = M1.F;
        subIdx1 = M1.IDX;
        [~, subord] = sort(subIdx1);
        F_tmp = F1(subord);
        family.partition = [family.partition, ai];
        F = [F F_tmp];
    end
end
[family_res, model] = spm_compare_families(F(2:end, :), family);
xp = family_res.exp_r;
% plotting figure
subplot(1, 2, 1)
bar(xp); ylabel('Exceedance probabilities');
xp
[~, best_ln_model] = max(xp);
xticks(1:numel(aname));
xticklabels(aname);
xlabel('Action model family')

% Learning model family
family = struct();
family.infer = 'RFX'; % Inference type: 'RFX' or 'FFX'
family.partition = []; % Partition: model-to-family mapping
family.names = lname;
F = [];
for li = 1:numel(lname)
    for ai = 1:numel(aname)
        file_name = ['bart_', lname{li}, '_', aname{ai}, '.csv'];
        M1 = readtable(fullfile(est_path, file_name));
        F1 = M1.F;
        subIdx1 = M1.IDX;
        [~, subord] = sort(subIdx1);
        F_tmp = F1(subord);
        family.partition = [family.partition, li];
        F = [F F_tmp];
    end
end
[family_res, model] = spm_compare_families(F(2:end, :), family);
xp = family_res.exp_r;
% plotting figure
subplot(1, 2, 2)
bar(xp); ylabel('Exceedance probabilities');
xp
[~, best_ln_model] = max(xp);
xticks(1:numel(l_names));
xticklabels(l_names);
xlabel('Learning model family')
set(gcf, 'color', 'w')
set(gcf, 'Position', [973 564 869 292])

%% find best learning model for each action model
best_model_per_action = cell(1, numel(aname)); i = 1;
f1 = figure;
for ai = 1:numel(aname)
    F = []; Model_label = {}; ii = 1;
    for li = 1:numel(lname)
        % model evidence & comparison
        file_name = ['bart_', lname{li}, '_', aname{ai}, '.csv'];
        M1 = readtable(fullfile(est_path, file_name));
        F1 = M1.F;
        subIdx1 = M1.IDX;
        [~, subord] = sort(subIdx1);
        F1 = F1(subord);
        F = [F F1];
        Model_label{ii} = file_name;
        ii = ii + 1;
    end
    [~, ~, ~, pxp, ~] = spm_BMS(F(1:end, :));
    % plotting figure
    subplot(1, numel(aname), ai)
    [a, b] = max(pxp);
    best_model_per_action{ai} = Model_label{b};
    
    bar(pxp); ylabel(aname{ai});
    xticks(1:numel(l_names));
    xticklabels(l_names);
    xlabel('Learning model')
end
set(gcf, 'color', 'w')
set(gcf, 'Position', [182 442 1719 420])
%
F = []; model_names = {}; ii = 1;
for ai = 1:numel(best_model_per_action)
    file_name = best_model_per_action{ai};
    M1 = readtable(fullfile(est_path, file_name));
    F1 = M1.F;
    subIdx1 = M1.IDX;
    [~, subord] = sort(subIdx1);
    F1 = F1(subord);
    F = [F F1];
    model_name_tmp = extractBetween(string(file_name), 'bart_', '.csv'); 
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
figure; bar(pxp); ylabel('PXP');
model_names
xticks(1:numel(model_names));
xticklabels(model_names);

set(gcf, 'color', 'w')
set(gcf, 'Position', [1184 179 717 373])

%exportgraphics(f1, fullfile(root_path, 'results', 'Figures', 'MC_allcomb.pdf'))

