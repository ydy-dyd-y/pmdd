clear
clc
close all
root_path = fileparts(fileparts(pwd));
tool_path = fullfile(root_path, 'tools');
addpath(genpath(tool_path));
rmpath(genpath(fullfile(tool_path, 'eeglab2024.2')))

orig_labels = {'Cont_Cing_1_L', 'Cont_Cing_1_R', 'Cont_PFCl_1_L', 'Cont_PFCl_1_R', 'Cont_PFCl_2_R', 'Cont_PFCl_3_R', 'Cont_PFCl_4_R', 'Cont_PFCmp_1_R', 'Cont_Par_1_L', 'Cont_Par_1_R', 'Cont_Par_2_R', 'Cont_pCun_1_L', 'Cont_pCun_1_R', 'Default_PFC_1_L', 'Default_PFC_2_L', 'Default_PFC_3_L', 'Default_PFC_4_L', 'Default_PFC_5_L', 'Default_PFC_6_L', 'Default_PFC_7_L', 'Default_PFCdPFCm_1_R', 'Default_PFCdPFCm_2_R', 'Default_PFCdPFCm_3_R', 'Default_PFCv_1_R', 'Default_PFCv_2_R', 'Default_Par_1_L', 'Default_Par_1_R', 'Default_Par_2_L', 'Default_Temp_1_L', 'Default_Temp_1_R', 'Default_Temp_2_L', 'Default_Temp_2_R', 'Default_Temp_3_R', 'Default_pCunPCC_1_L', 'Default_pCunPCC_1_R', 'Default_pCunPCC_2_L', 'Default_pCunPCC_2_R', 'DorsAttn_FEF_1_L', 'DorsAttn_FEF_1_R', 'DorsAttn_Post_1_L', 'DorsAttn_Post_1_R', 'DorsAttn_Post_2_L', 'DorsAttn_Post_2_R', 'DorsAttn_Post_3_L', 'DorsAttn_Post_3_R', 'DorsAttn_Post_4_L', 'DorsAttn_Post_4_R', 'DorsAttn_Post_5_L', 'DorsAttn_Post_5_R', 'DorsAttn_Post_6_L', 'DorsAttn_PrCv_1_L', 'DorsAttn_PrCv_1_R', 'Limbic_OFC_1_L', 'Limbic_OFC_1_R', 'Limbic_TempPole_1_L', 'Limbic_TempPole_1_R', 'Limbic_TempPole_2_L', 'SalVentAttn_FrOperIns_1_L', 'SalVentAttn_FrOperIns_1_R', 'SalVentAttn_FrOperIns_2_L', 'SalVentAttn_Med_1_L', 'SalVentAttn_Med_1_R', 'SalVentAttn_Med_2_L', 'SalVentAttn_Med_2_R', 'SalVentAttn_Med_3_L', 'SalVentAttn_PFCl_1_L', 'SalVentAttn_ParOper_1_L', 'SalVentAttn_TempOccPar_1_R', 'SalVentAttn_TempOccPar_2_R', 'SomMot_1_L', 'SomMot_1_R', 'SomMot_2_L', 'SomMot_2_R', 'SomMot_3_L', 'SomMot_3_R', 'SomMot_4_L', 'SomMot_4_R', 'SomMot_5_L', 'SomMot_5_R', 'SomMot_6_L', 'SomMot_6_R', 'SomMot_7_R', 'SomMot_8_R', 'Vis_1_L', 'Vis_1_R', 'Vis_2_L', 'Vis_2_R', 'Vis_3_L', 'Vis_3_R', 'Vis_4_L', 'Vis_4_R', 'Vis_5_L', 'Vis_5_R', 'Vis_6_L', 'Vis_6_R', 'Vis_7_L', 'Vis_7_R', 'Vis_8_L', 'Vis_8_R', 'Vis_9_L'};
n_net = 7; atlas = 'Schaefer100';
load(fullfile(root_path, 'data', 'neuro', atlas, [atlas, '_subcortex_', num2str(n_net), 'system.mat']), 'lab', 'cortex_label');
if n_net == 7
    net = {'VIS','SOM','DAN', 'VAN', 'LIM', 'FPN', 'DMN', 'SC'};
elseif n_net == 17
    net = {'VISCent', 'VISPer', 'SOMa','SOMb', 'DATa', 'DATb', 'VATa', 'VATb', 'LIMa', 'LIMb', 'ContA', 'ContB', 'ContC', 'DMNa', 'DMNb', 'DMNc', 'TP', 'SC'};
end
target_labels = cortex_label; n_roi = numel(target_labels);
converted_orig = regexprep(orig_labels, '^(.*)_(L|R)$', '$2H_$1');
[~, sort_idx] = ismember(target_labels, converted_orig);

freq_range = [1 40];     % range for aperiodic fitting
AP_type = 1; % 2; %
if AP_type == 2
    abs_ = 1; seg_len = 5;
    if abs_ == 1
        res_path = fullfile(root_path, 'results', 'neuro', 'ap', sprintf('APparams_fr%d_%d_sl%d.mat', freq_range(1), freq_range(2), seg_len));
    else
        res_path = fullfile(root_path, 'results', 'neuro', 'ap', sprintf('APparams_fr%d_%d_sl%d_sign.mat', freq_range(1), freq_range(2), seg_len));
    end
    res_dat = load(res_path);
    
    offset_whole = res_dat.offset;
    exponent_whole = res_dat.exponent;
    knee_whole = res_dat.knee;
elseif AP_type == 1
    target_dir = fullfile(root_path, 'results', 'neuro', 'fooof', 'res');
    file_pattern = sprintf('*fr_%d_%d.mat', freq_range(1), freq_range(2));

    % Find matching files
    files = dir(fullfile(target_dir, file_pattern));
    matched_file_name = sort({files.name});

    fprintf('Number of files: %d\n', numel(matched_file_name));
    disp(matched_file_name');

    mean_offset = cell(numel(matched_file_name), 1);
    mean_exponent = cell(numel(matched_file_name), 1);
    mean_pow_f0 = cell(numel(matched_file_name), 1);
    for si = 1:numel(matched_file_name)

        file_name = matched_file_name{si};
        data_tmp = load(fullfile(target_dir, file_name));

        % Shape: (60, 100)
        mean_offset_this_epoch = data_tmp.mean_offset_this_epoch;
        mean_exponent_this_epoch = data_tmp.mean_exponent_this_epoch;
        mean_pow_f0_this_epoch = data_tmp.mean_pow_f0_this_epoch;

        % Python: np.nanmean(..., axis=0)
        % MATLAB: mean(..., dim=1, 'omitnan')
        mean_offset_indi = squeeze(mean(mean_offset_this_epoch, 1, 'omitnan'));
        mean_exponent_indi = squeeze(mean(mean_exponent_this_epoch, 1, 'omitnan'));
        mean_pow_f0_indi = squeeze(mean(mean_pow_f0_this_epoch, 1, 'omitnan'));
        % Reorder according to sort_idx
        mean_offset{si} = mean_offset_indi(sort_idx);
        mean_exponent{si} = mean_exponent_indi(sort_idx);
        mean_pow_f0{si} = mean_pow_f0_indi(sort_idx);
    end

    % Python: np.stack(mean_offset)
    % MATLAB: cat(3, ...) followed by permute
    offset_whole = vertcat(mean_offset{:});
    exponent_whole = vertcat(mean_exponent{:});
    pow_f0_whole = vertcat(mean_pow_f0{:});

    fprintf('offset shape: %s\n', mat2str(size(offset_whole)));
    fprintf('exponent shape: %s\n', mat2str(size(exponent_whole)));
    fprintf('pow_f0 shape: %s\n', mat2str(size(pow_f0_whole)));
end

%% 1. Uploading beta coefficient
nmode = 200;
use_mode = 200;
eigenmode_type = 'ST';
rm_list = [4, 5, 6, 7];
if eigenmode_type(1) == 'S'
    save_folder = fullfile(root_path, "data", "neuro", "eigenmode", "surface");
elseif eigenmode_type(1) == 'C' 
    save_folder = fullfile(root_path, "data", "neuro", "eigenmode", "connectome");
    if eigenmode_type(2) == 'I'
        rm_list = [4, 5, 6];
    end
end

for hem_i = ['L', 'R']
    file_pattern = sprintf('subj*recon_beta_cell_%s_emode_%d.mat', hem_i, nmode);
    if eigenmode_type(1) == 'T'
        file_pattern = ['T_' file_pattern];
    end
    files = dir(fullfile(save_folder, file_pattern));
    [~, sort_idx_tmp] = sort({files.name});
    files = files(sort_idx_tmp);
    matched_files = {files.name};
    
    disp(numel(matched_files))
    disp(matched_files)
    % Initialize result matrix
    X = [];
    si = 1;
    for di = 1:numel(matched_files)
        if ismember(di, rm_list)  %여기서 step2_2의 피험자 데이터는 제외
            full_path = fullfile(save_folder, matched_files{di});
            tmp = load(full_path, 'recon_beta_cell');
            recon_beta_cell = tmp.recon_beta_cell;
            Nsession = size(recon_beta_cell, 2);
            disp(sprintf('%s : Nsession = %d', matched_files{di}, Nsession))
            continue
        end
        full_path = fullfile(save_folder, matched_files{di});
        tmp = load(full_path, 'recon_beta_cell');
        recon_beta_cell = tmp.recon_beta_cell;
        Nsession = size(recon_beta_cell, 2);
        for ssi = 1:Nsession
            coef = recon_beta_cell{1,ssi}{use_mode};  % (use_mode x T)
            X = cat(3, X, abs(coef));
            si = si + 1;
        end
    end
    eval(sprintf('X_%s = squeeze(mean(X, 2));', hem_i));
end
%% Subcortical eigenmode coefficient
nmode = 31;
use_mode = 31;
subc_ls = {'hippo', 'striatum', 'tha'};
save_folder = fullfile(root_path, "data", "neuro", "eigenmode", "volume");
for subc = subc_ls
    for hem_i = ['L', 'R']
        file_pattern = sprintf('T_subj*_%s_recon_beta_cell_%s_emode_%d.mat', subc{1}, hem_i, nmode);
        files = dir(fullfile(save_folder, file_pattern));
        [~, sort_idx_tmp] = sort({files.name});
        files = files(sort_idx_tmp);
        matched_files = {files.name};

        disp(numel(matched_files))
        disp(matched_files)
        % Initialize result matrix
        X = [];
        si = 1;
        for di = 1:numel(matched_files)
            if ismember(di, rm_list)  %여기서 step2_2의 피험자 데이터는 제외
                full_path = fullfile(save_folder, matched_files{di});
                tmp = load(full_path, 'subc_recon_beta_cell');
                recon_beta_cell = tmp.subc_recon_beta_cell;
                Nsession = size(recon_beta_cell, 2);
                disp(sprintf('%s : Nsession = %d', matched_files{di}, Nsession))
                continue
            end
            full_path = fullfile(save_folder, matched_files{di});
            tmp = load(full_path, 'subc_recon_beta_cell');
            recon_beta_cell = tmp.subc_recon_beta_cell;
            Nsession = size(recon_beta_cell, 2);
            for ssi = 1:Nsession
                coef = recon_beta_cell{1,ssi}{use_mode};  % (use_mode x T)
                X = cat(3, X, abs(coef));
                si = si + 1;
            end
        end
        eval(sprintf('X_%s_%s = squeeze(mean(X, 2));', subc{1}, hem_i));
    end
end
%
ln = 'beUp0dcsr';
an = 'efegc2';
no_trigger_idx1 = [24, 28, 29, 30];

params_est = readtable(fullfile(root_path, 'results', 'behav', ...
                    'bart', 'est1', ['bart_', ln, '_', an, '.csv']));
params_est(1, :) = [];
params_est_sorted = sortrows(params_est, 'IDX', 'ascend');
params_est_sorted = params_est_sorted(:, 1:size(params_est_sorted, 2) - 2);

preproc_data = readtable(fullfile(root_path, 'data', 'behav', 'bart', 'bart_preproc_data.csv'));
[G, id_list] = findgroups(preproc_data.ID);
nmax = splitapply(@(x)x(1), preproc_data.nmax_pumps, G);

params_est_sorted_resid = params_est_sorted;
params_est_sorted_resid.NMP = categorical(nmax);

parameters = params_est_sorted.Properties.VariableNames;
for i = parameters
    formula = [i{1}, ' ~ NMP'];
    lm = fitlm(params_est_sorted_resid, formula);
    z_resid = lm.Residuals.Raw;
    params_est_sorted_resid.(i{1}) = z_resid;
end
params_est_sorted_resid(:, 'NMP') = [];
X = table2array(params_est_sorted_resid);
Xz = zscore(X);
[coeff, score, latent, tsquared, explained] = pca(Xz);

num_par = numel(parameters);
for pc = 1:num_par
    pc_score = score(:, pc);
    params_est_sorted_resid.(sprintf('PC%s', num2str(pc))) = pc_score;
end
%
BART_metrics = {'AMP', 'AVPAMP', 'PFMP', 'NMP'};
preproc_data.ID  = string(preproc_data.ID);
preproc_data.pop = upper(string(preproc_data.pop));

[G, subjID_list] = findgroups(preproc_data.ID);
nSubj = numel(subjID_list);

% pop == FALSE인 trial만
idx_no_pop = preproc_data.pop == "FALSE";

AMP = splitapply(@mean, preproc_data.npumps(idx_no_pop), G(idx_no_pop));
VAR = splitapply(@var,  preproc_data.npumps(idx_no_pop), G(idx_no_pop));
AVPAMP = VAR ./ AMP;

NMP = splitapply(@unique, preproc_data.nmax_pumps, G);
PFMP = nan(nSubj,1);

for i = 1:nSubj
    data = preproc_data(G==i,:);
    idx = find(data.pop=="TRUE") + 1;
    idx(idx > height(data)) = [];   % 마지막 trial에서 pop된 경우 제외

    PFMP(i) = mean(data.npumps(idx));
end

params_est_sorted = table(AMP, AVPAMP, PFMP, NMP, 'VariableNames', BART_metrics);
params_est_sorted_resid2 = params_est_sorted;
params_est_sorted_resid2.NMP = categorical(nmax);

parameters = params_est_sorted.Properties.VariableNames;
for i = parameters
    try
        formula = [i{1}, ' ~ NMP'];
        lm = fitlm(params_est_sorted_resid2, formula);
        z_resid = lm.Residuals.Raw;
        params_est_sorted_resid2.(i{1}) = z_resid;
    catch
        continue
    end
end

params_est_sorted_resid = [params_est_sorted_resid, params_est_sorted_resid2];
params_est_sorted_resid(:, 'NMP') = [];

params_est_sorted_resid_valid = params_est_sorted_resid;
params_est_sorted_resid_valid(no_trigger_idx1, :) = [];

%%
close all
y_var_type = 1; sig_type = 1; pi = 5;
brain_loc = 'c'; subc_idx = 2; thres_num  = 10; within_subj = 0; 
if y_var_type == 1
    table_t = array2table(exponent_whole, 'VariableNames', target_labels);
elseif y_var_type == 2
    table_t = array2table(pow_f0_whole, 'VariableNames', target_labels);
end
% table_t = array2table(offset_whole, 'VariableNames', target_labels);

phase_ord = readtable(fullfile(root_path, 'data', 'survey', 'phase_ord.csv'));
phase_ord(20, :) = [];   % N113_004_bart.csv
phase_ord(no_trigger_idx1, :) = [];
table_t = [table_t, phase_ord(:, {'phase1', 'ID'})];
table_t.ID = extractBefore(string(table_t.ID), '_');
table_valid = [table_t, params_est_sorted_resid_valid];
subject_ids = table_valid.ID;

thres = 0.05;
if sig_type == 1
    par_r_values_tmp = []; par_p_values_tmp = [];
    for roi = 1:n_roi
        y_var = target_labels{roi};
        bpi = params_est_sorted_resid_valid.Properties.VariableNames(pi);
        formula = sprintf('%s ~ %s + (1|ID)', y_var, bpi{1});
        table_valid_tmp = table_valid(:, {y_var, bpi{1}, 'ID'});
        model = fitlme(table_valid_tmp, formula, 'FitMethod', 'REML', 'Optimizer', 'quasinewton');
    
        coefTbl = model.Coefficients;
        coefTbl = coefTbl(strcmp(coefTbl.Name, bpi{1}), :);
        res_table = [coefTbl.Estimate(1), coefTbl.tStat(1), coefTbl.pValue(1)];
        %fprintf('%s Estimate=%8.4f  t=%7.3f  p=%.4g\n', bpi{1}, res_table);
        par_p_values_tmp = [par_p_values_tmp, res_table(3)];
        par_r_values_tmp = [par_r_values_tmp, res_table(1)];
    end
    sig_idx = find(par_p_values_tmp < thres);
    %[~, sig_idx] = maxk(abs(par_r_values_tmp), thres_num);
elseif sig_type == 2
    phase_r_values = []; phase_p_values = [];
    for roi = 1:n_roi
        y_var = target_labels{roi};
        formula = sprintf('%s ~ phase1 + (1|ID)', y_var);
        table_valid_tmp = table_t(:, {y_var, 'phase1', 'ID'});
        model = fitlme(table_valid_tmp, formula, 'FitMethod', 'REML', 'Optimizer', 'quasinewton');
        p_tmp = model.Coefficients.pValue(2);
        r_tmp = model.Coefficients.Estimate(2);
        phase_r_values = [phase_r_values; r_tmp];
        phase_p_values = [phase_p_values; p_tmp];
    end
    sig_idx = find(phase_p_values < thres);
    %[~, sig_idx] = maxk(abs(phase_r_values), thres_num);
end
disp(length(sig_idx))

hem = 'B' ;
start_mode = 2;
end_mode = 10;
if brain_loc == 'c'
    if hem == 'B'
        X = [X_L(start_mode:end_mode, :); X_R(start_mode:end_mode, :)];
    else
        eval(sprintf('X = X_%s(start_mode:end_mode, :);', hem));
    end
elseif brain_loc == 's'
    subc = subc_ls{subc_idx}
    if hem == 'B'
        eval(sprintf('X_L_tmp = X_%s_L;', subc))
        eval(sprintf('X_R_tmp = X_%s_R;', subc))
        X = [X_L_tmp(start_mode:end_mode, :); X_R_tmp(start_mode:end_mode, :)];
    else
        eval(sprintf('X = X_%s_%s(start_mode:end_mode, :);', subc, hem));
    end
end

X(:, 20) = [];
X(:, no_trigger_idx1) = [];
%{
%% LME
p_values = []; r_values = []; q_values = [];
for roi = sig_idx
    eeg_sig = [table_t(:, roi), table_t(:, 'ID')];
    formula = sprintf('%s ~ Var1 + (1|ID)', target_labels{roi});
    p_values_tmp = []; r_values_tmp = [];
    for mi = 1:size(X, 1)
        mc = X(mi, :);
        df = [eeg_sig, table(mc')];
        model = fitlme(df, formula, 'FitMethod', 'REML', 'Optimizer', 'quasinewton');

        coefTbl = model.Coefficients;
        coefTbl = coefTbl(strcmp(coefTbl.Name, 'Var1'), :);
        p_values_tmp = [p_values_tmp, coefTbl.pValue(1)];
        r_values_tmp = [r_values_tmp, coefTbl.Estimate(1)];
    end
    q_values_tmp = mafdr(p_values_tmp, 'BHFDR', true);
    q_values = [q_values; q_values_tmp];
    r_values = [r_values; r_values_tmp];
    p_values = [p_values; p_values_tmp];
end
%}

% PLSregress
% Subject-wise centering
X = X';
Y = offset_whole(:, sig_idx);
Xc = zeros(size(X));
Yc = zeros(size(Y));
for si = unique(subject_ids)'
    idx = subject_ids == si;
    Xc(idx,:) = X(idx,:) - mean(X(idx,:), 1);
    Yc(idx,:) = Y(idx,:) - mean(Y(idx,:), 1);
end

% Z-score
Xc = zscore(Xc);
Yc = zscore(Yc);

% PLS regression
ncomp = 1;
[XL,YL,XS,YS,BETA,PCTVAR,MSE,stats] = plsregress(Xc, Yc, ncomp);

% Observed latent correlation
r_obs = zeros(1,ncomp);
for ci = 1:ncomp
    r_obs(ci) = corr(XS(:,ci), YS(:,ci));
end

% Permutation test
nperm = 10000;
r_perm = zeros(nperm, ncomp);
for pi = 1:nperm
    Xperm = Xc;
    if within_subj == 1
        % Shuffle within each subject
        for si = unique(subject_ids)'
            idx = find(subject_ids == si);
            perm_idx = idx(randperm(length(idx)));
            Xperm(idx,:) = Xc(perm_idx,:);
        end
    else
        % Shuffle whole data
        idx = linspace(1, length(subject_ids), length(subject_ids));
        perm_idx = idx(randperm(length(idx)));
        Xperm(idx,:) = Xc(perm_idx,:);
    end
    % Refit PLS
    [~,~,XS_p,YS_p] = plsregress(Xperm, Yc, ncomp);
    for ci = 1:ncomp
        r_perm(pi,ci) = corr(XS_p(:,ci), YS_p(:,ci));
    end
end

% Permutation p-values
p_perm = zeros(1, ncomp);
for ci = 1:ncomp
    p_perm(ci) = (sum(abs(r_perm(:,ci)) >= abs(r_obs(ci))) + 1) / (nperm + 1);
end

% Results
result_table = table((1:ncomp)', r_obs', p_perm', PCTVAR(1,:)', PCTVAR(2,:)', ...
    'VariableNames', {'Component','Latent_r','Permutation_p', 'X_Variance','Y_Variance'});
disp(result_table)

%%
figure;
tiledlayout(1,ncomp);
for ci = 1:ncomp
    nexttile;

    histogram(abs(r_perm(:,ci)), 40, 'Normalization','probability');

    hold on;

    xline(abs(r_obs(ci)), 'r-', 'LineWidth', 2);

    xlabel('|Latent correlation|');
    ylabel('Probability');

    title(sprintf('LV%d: r=%.3f, p=%.4f', ci, r_obs(ci), p_perm(ci)));

    set(gca,'Box','off');
end

%% Grid test
close all
y_var_type = 1; within_subj = 0;
sig_type = 1; pi = 4; num_tr = 5; thres_type = 1; thres = 0.05;
brain_loc = 'c'; hem = 'B' ; subc_idx = 2; 
if y_var_type == 1
    title_name = 'Exponent';
    table_t = array2table(exponent_whole, 'VariableNames', target_labels);
elseif y_var_type == 2
    title_name = 'Power at reference frequency';
    table_t = array2table(pow_f0_whole, 'VariableNames', target_labels);
elseif y_var_type == 3
    title_name = 'Offset';
    table_t = array2table(offset_whole, 'VariableNames', target_labels);
end

phase_ord = readtable(fullfile(root_path, 'data', 'survey', 'phase_ord.csv'));
phase_ord(20, :) = [];   % N113_004_bart.csv
phase_ord(no_trigger_idx1, :) = [];
table_t = [table_t, phase_ord(:, {'phase1', 'ID'})];
table_t.ID = extractBefore(string(table_t.ID), '_');
table_valid = [table_t, params_est_sorted_resid_valid];
subject_ids = table_valid.ID;

if sig_type == 1
    bpi = params_est_sorted_resid_valid.Properties.VariableNames(pi);
    par_r_values_tmp = []; par_p_values_tmp = [];
    for roi = 1:n_roi
        y_var = target_labels{roi};
        
        formula = sprintf('%s ~ %s + (1|ID)', y_var, bpi{1});
        table_valid_tmp = table_valid(:, {y_var, bpi{1}, 'ID'});
        model = fitlme(table_valid_tmp, formula, 'FitMethod', 'REML', 'Optimizer', 'quasinewton');
    
        coefTbl = model.Coefficients;
        coefTbl = coefTbl(strcmp(coefTbl.Name, bpi{1}), :);
        res_table = [coefTbl.Estimate(1), coefTbl.tStat(1), coefTbl.pValue(1)];
        %fprintf('%s Estimate=%8.4f  t=%7.3f  p=%.4g\n', bpi{1}, res_table);
        par_p_values_tmp = [par_p_values_tmp, res_table(3)];
        par_r_values_tmp = [par_r_values_tmp, res_table(1)];
    end
    if thres_type == 1
        sig_idx = find(par_p_values_tmp < thres);
    else
        if hem == 'R'
            [~, sig_idx] = maxk(abs(par_r_values_tmp(51:100)), num_tr);
            sig_idx = sig_idx + 50;
        elseif hem == 'L'
            [~, sig_idx] = maxk(abs(par_r_values_tmp(1:50)), num_tr);
        else
            [~, sig_idx] = maxk(abs(par_r_values_tmp), num_tr);
        end
    end
elseif sig_type == 2
    phase_r_values = []; phase_p_values = [];
    for roi = 1:n_roi
        y_var = target_labels{roi};
        formula = sprintf('%s ~ phase1 + (1|ID)', y_var);
        table_valid_tmp = table_t(:, {y_var, 'phase1', 'ID'});
        model = fitlme(table_valid_tmp, formula, 'FitMethod', 'REML', 'Optimizer', 'quasinewton');
        p_tmp = model.Coefficients.pValue(2);
        r_tmp = model.Coefficients.Estimate(2);
        phase_r_values = [phase_r_values; r_tmp];
        phase_p_values = [phase_p_values; p_tmp];
    end
    if thres_type == 1
        sig_idx = find(phase_p_values < thres);
    else
        [~, sig_idx] = maxk(abs(phase_r_values), num_tr);
    end
end
if hem == 'R'
    sig_idx = sig_idx(sig_idx > 50);
elseif hem == 'L'
    sig_idx = sig_idx(sig_idx <= 50);
end
tic
start_modes = 2;
if brain_loc == 'c'
    end_modes = 5:30;
elseif brain_loc == 's'
    subc = subc_ls{subc_idx}
    end_modes = 18:31;
end

f = figure('Color', 'w'); f.Position = [680 596 553 282];
for sti = 1:length(start_modes)
    start_mode = start_modes(sti);
    subplot(1, length(start_modes), sti)
    r_tot = []; p_tot = []; X_var_tot = []; Y_var_tot = [];
    for end_mode = end_modes
        if brain_loc == 'c'
            if hem == 'B'
                X = [X_L(start_mode:end_mode, :); X_R(start_mode:end_mode, :)];
            else
                eval(sprintf('X = X_%s(start_mode:end_mode, :);', hem));
            end
        elseif brain_loc == 's'
            if hem == 'B'
                eval(sprintf('X_L_tmp = X_%s_L;', subc))
                eval(sprintf('X_R_tmp = X_%s_R;', subc))
                X = [X_L_tmp(start_mode:end_mode, :); X_R_tmp(start_mode:end_mode, :)];
            else
                eval(sprintf('X = X_%s_%s(start_mode:end_mode, :);', subc, hem));
            end
        end
        X(:, 20) = [];
        X(:, no_trigger_idx1) = [];

        % PLSregress
        % Subject-wise centering
        X = X';
        if y_var_type == 1
            Y = exponent_whole(:, sig_idx);
        elseif y_var_type == 2
            Y = pow_f0_whole(:, sig_idx);
        end

        Xc = zeros(size(X));
        Yc = zeros(size(Y));
        for si = unique(subject_ids)'
            idx = subject_ids == si;
            Xc(idx,:) = X(idx,:) - mean(X(idx,:), 1);
            Yc(idx,:) = Y(idx,:) - mean(Y(idx,:), 1);
        end
        Xc = X; Yc = Y;

        % Z-score
        Xc = zscore(Xc);
        Yc = zscore(Yc);

        % PLS regression
        ncomp = 1;
        [XL,YL,XS,YS,BETA,PCTVAR,MSE,stats] = plsregress(Xc, Yc, ncomp);

        % Observed latent correlation
        r_obs = zeros(1,ncomp);
        for ci = 1:ncomp
            r_obs(ci) = corr(XS(:,ci), YS(:,ci));
        end

        % Permutation test
        nperm = 10000;
        r_perm = zeros(nperm, ncomp);
        for pi = 1:nperm
            Xperm = Xc;
            if within_subj == 1
                % Shuffle within each subject
                for si = unique(subject_ids)'
                    idx = find(subject_ids == si);
                    perm_idx = idx(randperm(length(idx)));
                    Xperm(idx,:) = Xc(perm_idx,:);
                end
            else
                idx = linspace(1, length(subject_ids), length(subject_ids));
                perm_idx = idx(randperm(length(idx)));
                Xperm(idx,:) = Xc(perm_idx,:);
            end
            % Refit PLS
            [~,~,XS_p,YS_p] = plsregress(Xperm, Yc, ncomp);
            for ci = 1:ncomp
                r_perm(pi,ci) = corr(XS_p(:,ci), YS_p(:,ci));
            end
        end

        % Permutation p-values
        p_perm = zeros(1, ncomp);
        for ci = 1:ncomp
            p_perm(ci) = (sum(abs(r_perm(:,ci)) >= abs(r_obs(ci))) + 1) / (nperm + 1);
        end
        r_tot = [r_tot; r_obs];
        p_tot = [p_tot; p_perm];
        X_var_tot = [X_var_tot; PCTVAR(1,:)];
        Y_var_tot = [Y_var_tot; PCTVAR(2,:)];
        % Results
        result_table = table(start_mode, end_mode, r_obs', p_perm', PCTVAR(1,:)', PCTVAR(2,:)', ...
            'VariableNames', {'Start','End','Latent_r','Permutation_p', 'X_Variance','Y_Variance'});
        disp(result_table)
        
    end
    plot(end_modes, r_tot, 'LineWidth', 1.5)
    hold on
    plot(end_modes, p_tot, 'LineWidth', 1.5)
    hold on
    plot(end_modes, X_var_tot, 'LineWidth', 1.5)
    hold on
    plot(end_modes, Y_var_tot, 'LineWidth', 1.5)
    lgd = legend({'Latent r', 'p-value', 'X variance', 'Y variance'}, 'FontSize', 8, 'FontWeight', 'bold');
    lgd.NumColumns = 2; lgd.ItemTokenSize = [10 8];   % [선 길이, 높이]
    lgd.Units = 'normalized'; %lgd.Position(2) = lgd.Position(2) - .1;
    hold on
    ylim([0, max([max(r_tot), max(X_var_tot), max(Y_var_tot), max(p_tot)]) + .1])
    %ylim([0, .75])
    xlabel('End mode', 'FontSize', 12)
    if thres_type == 1
        if sig_type == 1
            title(sprintf('Y : %s in %s-correlated regions', title_name, bpi{1}), 'FontSize', 12)
        elseif sig_type == 2
            title(sprintf('Y : %s in phase-correlated regions', title_name), 'FontSize', 12)
        end 
    else
        if sig_type == 1
            title(sprintf('Y : %d regions with the highest correlation of %s \n to %s', num_tr, title_name, bpi{1}))
        elseif sig_type == 2
            title(sprintf('Y : %d regions with the highest correlation of %s \n to phase', num_tr, title_name))
        end
    end
    yline(.05, 'k--', 'HandleVisibility', 'off');
end
if sig_type == 1
    exportgraphics(f, fullfile(root_path, 'results', 'Figures', ...
        sprintf('Figure10_%s_%s_%d.pdf', bpi{1}, title_name(1:3), thres_type)))
    exportgraphics(f, fullfile(root_path, 'results', 'Figures', ...
        sprintf('Figure10_%s_%s_%d.jpg', bpi{1}, title_name(1:3), thres_type)), 'Resolution', 300);
elseif sig_type == 2
    exportgraphics(f, fullfile(root_path, 'results', 'Figures', ...
        sprintf('Figure10_phase_%s_%d.pdf', title_name(1:3), thres_type)))
    exportgraphics(f, fullfile(root_path, 'results', 'Figures', ...
        sprintf('Figure10_phase_%s_%d.jpg', title_name(1:3), thres_type)), 'Resolution', 300);
end
toc

%%
start_mode = 3;
end_list = 12:25;
ncomp = 1;

% X_all: observations × X variables
% Y_all: observations × Y variables
% subject_id: observations × 1

subjects = unique(subject_ids);

cv_R2 = nan(numel(end_list), 1);
cv_MSE = nan(numel(end_list), 1);

for ei = 1:numel(end_list)
    end_mode = end_list(ei);
    if brain_loc == 'c'
        if hem == 'B'
            X = [X_L(start_mode:end_mode, :); X_R(start_mode:end_mode, :)];
        else
            eval(sprintf('X = X_%s(start_mode:end_mode, :);', hem));
        end
    elseif brain_loc == 's'
        if hem == 'B'
            eval(sprintf('X_L_tmp = X_%s_L;', subc))
            eval(sprintf('X_R_tmp = X_%s_R;', subc))
            X = [X_L_tmp(start_mode:end_mode, :); X_R_tmp(start_mode:end_mode, :)];
        else
            eval(sprintf('X = X_%s_%s(start_mode:end_mode, :);', subc, hem));
        end
    end
    X(:, 20) = [];
    X(:, no_trigger_idx1) = [];

    % PLSregress
    % Subject-wise centering
    X = X';
    Y = offset_whole(:, sig_idx);
    Xc = X; Yc = Y;
    %{
    Xc = zeros(size(X));
    Yc = zeros(size(Y));
    for si = unique(subject_ids)'
        idx = subject_ids == si;
        Xc(idx,:) = X(idx,:) - mean(X(idx,:), 1);
        Yc(idx,:) = Y(idx,:) - mean(Y(idx,:), 1);
    end

    % Z-score
    Xc = zscore(Xc);
    Yc = zscore(Yc);
    %}
    Y_pred = nan(size(Yc));
    for si = 1:numel(subjects)
        % Leave one subject out
        test_idx = ismember(subject_ids, subjects(si));
        train_idx = ~test_idx;

        X_train = Xc(train_idx, :);
        X_test  = Xc(test_idx, :);

        Y_train = Yc(train_idx, :);

        % Standardize using training data only
        muX = mean(X_train, 1);
        sdX = std(X_train, 0, 1);
        sdX(sdX == 0) = 1;

        muY = mean(Y_train, 1);
        sdY = std(Y_train, 0, 1);
        sdY(sdY == 0) = 1;

        X_train_z = (X_train - muX) ./ sdX;
        X_test_z  = (X_test  - muX) ./ sdX;
        Y_train_z = (Y_train - muY) ./ sdY;

        % Fit PLS
        [~,~,~,~,BETA] = plsregress(X_train_z, Y_train_z, ncomp);

        % Predict held-out subject
        Y_test_pred_z = [ones(sum(test_idx),1), X_test_z] * BETA;

        % Back-transform
        Y_pred(test_idx,:) = Y_test_pred_z .* sdY + muY;
    end

    % Cross-validated R² (per Y variable, then average)
    SS_res = sum((Yc - Y_pred).^2, 1);
    SS_tot = sum((Yc - mean(Yc,1)).^2, 1);

    R2_each_Y = 1 - SS_res ./ SS_tot;

    cv_R2(ei) = mean(R2_each_Y);
    cv_MSE(ei) = mean((Yc(:) - Y_pred(:)).^2);
end

result_cv = table(end_list', cv_R2, cv_MSE, ...
    'VariableNames', {'End', 'CV_R2', 'CV_MSE'});

disp(result_cv)