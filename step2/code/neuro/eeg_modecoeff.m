clear
clc
close all
root_path = fileparts(fileparts(pwd));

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
no_trigger_idx1 = [24, 28, 29, 30];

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

%% 1. Uploading beta coefficient
nmode = 200;
rm_list = [4, 5, 6, 7];
save_folder = fullfile(root_path, "data", "neuro", "eigenmode", "surface");
for hem_i = ['L', 'R']
    file_pattern = sprintf('T_subj*recon_beta_%s_emode_%d.mat', hem_i, nmode);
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
        if ismember(di, rm_list)
            continue
        end
        full_path = fullfile(save_folder, matched_files{di});
        tmp = load(full_path, 'recon_beta_cell');
        recon_beta_cell = tmp.recon_beta_cell;
        Nsession = size(recon_beta_cell, 2);
        for ssi = 1:Nsession
            coef = recon_beta_cell{1,ssi};  % (use_mode x T)
            X = cat(3, X, abs(coef));
            si = si + 1;
        end
    end
    eval(sprintf('X_%s = squeeze(mean(X, 2));', hem_i));
end

%% 
ln = 'beUp0dcsr';
an = 'efegc2';
params_est = readtable(fullfile(root_path, 'results', 'behav', 'bart',  ...
                              'est', sprintf('bart_%s_%s.csv', ln, an)));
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

params_est_sorted_resid_valid = params_est_sorted_resid;
params_est_sorted_resid_valid(no_trigger_idx1, :) = [];

%% Grid test
tic
num_tr_ls = 5:100;
start_mode = 2;
end_modes = 3:200;
nperm = 10000;

y_var_type = 2; sig_type = 1; par_idx = 5; thres_type = 2; thres = 0.05;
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
table_t = [table_t, params_est_sorted_resid_valid];
table_t_valid = rmmissing(table_t);
subject_ids = table_t_valid.ID;

r_tot_ls = []; p_tot_ls = []; X_var_tot_ls = []; Y_var_tot_ls = [];
for num_tr = num_tr_ls
    if sig_type == 1
        bpi = params_est_sorted_resid_valid.Properties.VariableNames(par_idx);
        par_r_values_tmp = []; par_p_values_tmp = [];
        for roi = 1:n_roi
            y_var = target_labels{roi};
            formula = sprintf('%s ~ %s + (1|ID)', y_var, bpi{1});
            table_valid_tmp = table_t_valid(:, {y_var, bpi{1}, 'ID'});
            model = fitlme(table_valid_tmp, formula, 'FitMethod', 'REML', 'Optimizer', 'quasinewton');
            coefTbl = model.Coefficients;
            coefTbl = coefTbl(strcmp(coefTbl.Name, bpi{1}), :);
            res_table = [coefTbl.Estimate(1), coefTbl.tStat(1), coefTbl.pValue(1)];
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
            table_valid_tmp = table_t_valid(:, {y_var, 'phase1', 'ID'});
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
    
    r_tot = []; p_tot = []; X_var_tot = []; Y_var_tot = [];
    for end_mode = end_modes
        if hem == 'B'
            X = [X_L(start_mode:end_mode, :); X_R(start_mode:end_mode, :)];
        else
            eval(sprintf('X = X_%s(start_mode:end_mode, :);', hem));
        end

        X(:, 20) = [];
        X(:, no_trigger_idx1) = [];

        % PLSregress
        
        X = X';
        if y_var_type == 1
            Y = exponent_whole(:, sig_idx);
        elseif y_var_type == 2
            Y = pow_f0_whole(:, sig_idx);
        elseif y_var_type == 3
            Y = offset_whole(:, sig_idx);
        end
        
        % Subject-wise centering
        Xc = zeros(size(X));
        Yc = zeros(size(Y));
        for si = unique(subject_ids)'
            idx = subject_ids == si;
            Xc(idx,:) = X(idx,:) - mean(X(idx,:), 1);
            Yc(idx,:) = Y(idx,:) - mean(Y(idx,:), 1);
        end

        valid_idx = find(all(~isnan(Yc), 2));
        X_valid = Xc(valid_idx, :);
        Y_valid = Yc(valid_idx, :);

        % Z-score
        Xc = zscore(X_valid);
        Yc = zscore(Y_valid);

        % PLS regression
        ncomp = 1;
        [XL,YL,XS,YS,BETA,PCTVAR,MSE,stats] = plsregress(Xc, Yc, ncomp);

        % Observed latent correlation
        r_obs = zeros(1,ncomp);
        for ci = 1:ncomp
            r_obs(ci) = corr(XS(:,ci), YS(:,ci));
        end

        % Permutation test
        r_perm = zeros(nperm, ncomp);
        for pi = 1:nperm
            Xperm = Xc;
            idx = linspace(1, size(Xc, 1), size(Xc, 1));
            perm_idx = idx(randperm(length(idx)));
            Xperm(idx,:) = Xc(perm_idx,:);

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
    r_tot_ls = [r_tot_ls, r_tot];
    p_tot_ls = [p_tot_ls, p_tot];
    X_var_tot_ls = [X_var_tot_ls, X_var_tot];
    Y_var_tot_ls = [Y_var_tot_ls, Y_var_tot];
end
toc
%% 2D plot
f = figure('Color', 'w'); f.Position = [-1628 215 1415 945];
subplot(2, 2, 1)
imagesc(r_tot_ls);        
set(gca, 'YDir', 'normal'); 
colorbar; 

xlabel('Including number of regions');
ylabel('End mode');
title('Latent r');

xticks(1:5:length(num_tr_ls)); 
yticks(1:5:length(end_modes));
xticklabels(num_tr_ls(1):5:num_tr_ls(end)); 
yticklabels(end_modes(1):5:end_modes(end));


subplot(2, 2, 2)
imagesc(p_tot_ls); 
set(gca, 'YDir', 'normal');
colorbar;          

hold on;
contour(1:size(p_tot_ls, 2), 1:size(p_tot_ls, 1), p_tot_ls, [0.05 0.05], 'k', 'LineWidth', 1.5);
hold off;

xlabel('Including number of regions');
ylabel('End mode');
title('p-value');

xticks(1:5:length(num_tr_ls)); 
yticks(1:5:length(end_modes));
xticklabels(num_tr_ls(1):5:num_tr_ls(end)); 
yticklabels(end_modes(1):5:end_modes(end));


subplot(2, 2, 3)
imagesc(X_var_tot_ls); 
set(gca, 'YDir', 'normal'); 
colorbar;

xlabel('Including number of regions');
ylabel('End mode');
title('X variance');

xticks(1:5:length(num_tr_ls)); 
yticks(1:5:length(end_modes));
xticklabels(num_tr_ls(1):5:num_tr_ls(end)); 
yticklabels(end_modes(1):5:end_modes(end));

subplot(2, 2, 4)
imagesc(Y_var_tot_ls); 
set(gca, 'YDir', 'normal');  
colorbar;              

xlabel('Including number of regions');
ylabel('End mode');
title('Y variance');

xticks(1:5:length(num_tr_ls)); 
yticks(1:5:length(end_modes));
xticklabels(num_tr_ls(1):5:num_tr_ls(end)); 
yticklabels(end_modes(1):5:end_modes(end));

if sig_type == 1
    exportgraphics(f, fullfile(root_path, 'results', 'Figures', ...
        sprintf('Figure9_%s_%s_%d.pdf', bpi{1}, title_name(1:3), thres_type)))
    exportgraphics(f, fullfile(root_path, 'results', 'Figures', ...
        sprintf('Figure9_%s_%s_%d.jpg', bpi{1}, title_name(1:3), thres_type)), 'Resolution', 300);
elseif sig_type == 2
    exportgraphics(f, fullfile(root_path, 'results', 'Figures', ...
        sprintf('Figure9_phase_%s_%d.pdf', title_name(1:3), thres_type)))
    exportgraphics(f, fullfile(root_path, 'results', 'Figures', ...
        sprintf('Figure9_phase_%s_%d.jpg', title_name(1:3), thres_type)), 'Resolution', 300);
end
