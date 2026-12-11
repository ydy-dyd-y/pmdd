clear
clc
close all
root_path = fileparts(fileparts(pwd));

tool_path = fullfile(root_path, 'tools');
addpath(genpath(fullfile(root_path, 'tools', 'eeglab2024.2', 'functions')));
EEG_path = fullfile(root_path, 'data', 'neuro', 'EEG');
eeg_cleaned_path = fullfile(EEG_path, 'eeg_cleaned_SE');

fs = 1000; % sampling rate (Hz)
WinLength = 1;
WinOverlap = 50;
WinAverage = 5;
step_sec = WinLength * (1 - WinOverlap/100);
freq_range = [1 40];

orig_labels = {'Cont_Cing_1_L', 'Cont_Cing_1_R', 'Cont_PFCl_1_L', 'Cont_PFCl_1_R', 'Cont_PFCl_2_R', 'Cont_PFCl_3_R', 'Cont_PFCl_4_R', 'Cont_PFCmp_1_R', 'Cont_Par_1_L', 'Cont_Par_1_R', 'Cont_Par_2_R', 'Cont_pCun_1_L', 'Cont_pCun_1_R', 'Default_PFC_1_L', 'Default_PFC_2_L', 'Default_PFC_3_L', 'Default_PFC_4_L', 'Default_PFC_5_L', 'Default_PFC_6_L', 'Default_PFC_7_L', 'Default_PFCdPFCm_1_R', 'Default_PFCdPFCm_2_R', 'Default_PFCdPFCm_3_R', 'Default_PFCv_1_R', 'Default_PFCv_2_R', 'Default_Par_1_L', 'Default_Par_1_R', 'Default_Par_2_L', 'Default_Temp_1_L', 'Default_Temp_1_R', 'Default_Temp_2_L', 'Default_Temp_2_R', 'Default_Temp_3_R', 'Default_pCunPCC_1_L', 'Default_pCunPCC_1_R', 'Default_pCunPCC_2_L', 'Default_pCunPCC_2_R', 'DorsAttn_FEF_1_L', 'DorsAttn_FEF_1_R', 'DorsAttn_Post_1_L', 'DorsAttn_Post_1_R', 'DorsAttn_Post_2_L', 'DorsAttn_Post_2_R', 'DorsAttn_Post_3_L', 'DorsAttn_Post_3_R', 'DorsAttn_Post_4_L', 'DorsAttn_Post_4_R', 'DorsAttn_Post_5_L', 'DorsAttn_Post_5_R', 'DorsAttn_Post_6_L', 'DorsAttn_PrCv_1_L', 'DorsAttn_PrCv_1_R', 'Limbic_OFC_1_L', 'Limbic_OFC_1_R', 'Limbic_TempPole_1_L', 'Limbic_TempPole_1_R', 'Limbic_TempPole_2_L', 'SalVentAttn_FrOperIns_1_L', 'SalVentAttn_FrOperIns_1_R', 'SalVentAttn_FrOperIns_2_L', 'SalVentAttn_Med_1_L', 'SalVentAttn_Med_1_R', 'SalVentAttn_Med_2_L', 'SalVentAttn_Med_2_R', 'SalVentAttn_Med_3_L', 'SalVentAttn_PFCl_1_L', 'SalVentAttn_ParOper_1_L', 'SalVentAttn_TempOccPar_1_R', 'SalVentAttn_TempOccPar_2_R', 'SomMot_1_L', 'SomMot_1_R', 'SomMot_2_L', 'SomMot_2_R', 'SomMot_3_L', 'SomMot_3_R', 'SomMot_4_L', 'SomMot_4_R', 'SomMot_5_L', 'SomMot_5_R', 'SomMot_6_L', 'SomMot_6_R', 'SomMot_7_R', 'SomMot_8_R', 'Vis_1_L', 'Vis_1_R', 'Vis_2_L', 'Vis_2_R', 'Vis_3_L', 'Vis_3_R', 'Vis_4_L', 'Vis_4_R', 'Vis_5_L', 'Vis_5_R', 'Vis_6_L', 'Vis_6_R', 'Vis_7_L', 'Vis_7_R', 'Vis_8_L', 'Vis_8_R', 'Vis_9_L'};
n_net = 7; atlas = 'Schaefer100';
load(fullfile(root_path, 'data', 'neuro', atlas, [atlas, '_subcortex_', num2str(n_net), 'system.mat']), 'lab', 'cortex_label');
if n_net == 7
    net = {'VIS','SOM','DAN', 'VAN', 'LIM', 'FPN', 'DMN', 'SC'};
elseif n_net == 17
    net = {'VISCent', 'VISPer', 'SOMa','SOMb', 'DATa', 'DATb', 'VATa', 'VATb', 'LIMa', 'LIMb', 'ContA', 'ContB', 'ContC', 'DMNa', 'DMNb', 'DMNc', 'TP', 'SC'};
end
target_labels = cortex_label;
converted_orig = regexprep(orig_labels, '^(.*)_(L|R)$', '$2H_$1');
[~, sort_idx] = ismember(target_labels, converted_orig);

subjects = {dir(fullfile(eeg_cleaned_path, "N*.set")).name};
subjects = erase(subjects, '.set');
subjects(20) = [];
n_data   = length(subjects);
Ntrial = 60;  

no_trigger_idx1 = [24, 28, 29, 30];
subjects(no_trigger_idx1) = [];

result_folder = fullfile(root_path, 'results', 'neuro', 'fooof', 'res');
if ~exist(result_folder)
    mkdir(result_folder)
end
%%
bands = struct('theta', [4 8], 'alpha', [8 12], 'beta', [13 30], 'gamma', [30 45]);
band_names = fieldnames(bands);
for si = 1:numel(subjects)
    subj = subjects{si};
    load(fullfile(root_path, 'results', 'neuro', 'fooof', sprintf('%s_fr_%d_%d', subj, freq_range(1), freq_range(2))), ...
        'all_results', 'bap', 'mh', 'Ntime')
    Nregions = numel(all_results{1, 1}.s_data.SPRiNT.channel);
   
    total_dur_sec = (Ntime - 1) / fs;
    t_grid = 0:step_sec:total_dur_sec;   % Common time grid covering the entire data duration
    nT = length(t_grid);

    % 1. Prepare empty arrays to store results per region (initialized with NaN)
    exponent_full = nan(Nregions, nT);
    offset_full   = nan(Nregions, nT);
    pow_f0_full   = nan(Nregions, nT);
    band_power_full = struct();
    for b = 1:length(band_names)
        band_power_full.(band_names{b}) = nan(Nregions, nT);
    end
    % 2. Map results from each segment onto the common grid
    for s = 1:length(all_results)
        sd = all_results{s}.s_data;
        fr = sd.Freqs;
        f0 = 10^(mean(log10(fr)));    % Approx. 16.9 Hz

        offset_sec = all_results{s}.abs_offset_sec;
        for r = 1:Nregions
            chan = sd.SPRiNT.channel(r);
            n_tbins = length(chan.aperiodics);
            for t = 1:n_tbins
                abs_t = chan.aperiodics(t).time + offset_sec;   % Absolute time (in seconds)

                % finding the closest grid index
                [~, grid_idx] = min(abs(t_grid - abs_t));

                % Skip if it deviates too far from the grid spacing (should rarely happen by design)
                if abs(t_grid(grid_idx) - abs_t) > step_sec/2 + 1e-6
                    continue
                end
                exponent_tmp = chan.aperiodics(t).exponent;
                offset_tmp = chan.aperiodics(t).offset;
                exponent_full(r, grid_idx) = exponent_tmp;
                offset_full(r, grid_idx) = offset_tmp;
                pow_f0_tmp = offset_tmp - exponent_tmp .* log10(f0);
                pow_f0_full(r, grid_idx) = pow_f0_tmp;

                % Find peaks detected in this time bin that fall into each frequency band
                pk = chan.data(t).peak_params;   % [center_freq, power, bandwidth]
                if isempty(pk) || (size(pk,1)==1 && all(pk==0))
                    continue   % No peaks in this time bin -> keep band power as NaN
                end

                for b = 1:length(band_names)
                    frange = bands.(band_names{b});
                    in_band = pk(:,1) >= frange(1) & pk(:,1) <= frange(2);
                    if any(in_band)
                        % If multiple peaks match, select the strongest (highest amplitude) one
                        band_power_full.(band_names{b})(r, grid_idx) = max(pk(in_band, 2));
                    end
                    % If no peak falls in_band -> no oscillation in that band -> keep as NaN
                    % (Whether to treat this as "power 0" or "missing" depends on study design)
                end
            end
        end
    end

    ID = subj(1:5); sess = subj(6:end);
    csv_file_name = [ID, sprintf('%03d', str2num(sess)), '_bart.csv'];
    T = readtable(fullfile(root_path, 'data', 'behav', 'bart', 'unprocessed', csv_file_name));
    Ntrial_indi = max(T.trials_thisN) + 1;

    EEG_set = pop_loadset(fullfile(eeg_cleaned_path, 'nocut', [subj, '.set']));
    trigger_type = {EEG_set.event.type};
    trigger_type = str2double(trigger_type);
    trigger_type = trigger_type(~isnan(trigger_type))';  % 2. Filter only non-NaN (numeric) values
    trigger_type = [trigger_type, linspace(1, length(trigger_type), length(trigger_type))', zeros(length(trigger_type), 1)];

    % Encode trial number in the 3rd column of trigger_type
    fix_time = find(trigger_type(:, 1) == 247);
    start_tmp = 2;
    for ti = 1:length(fix_time)
        end_tmp = fix_time(ti) - 2;
        trigger_type(start_tmp:end_tmp, 3) = ti;
        start_tmp = fix_time(ti) + 1;
    end
    if length(fix_time) < Ntrial
        end_tmp = size(trigger_type, 1) - 1;
        trigger_type(start_tmp:end_tmp, 3) = ti + 1;
    end

    erp_latency = {};
    for ti = 1:Ntrial
        h_idx = find(trigger_type(:, 3) == ti)';
        for hi = 1:length(h_idx)
            urevent_tmp = trigger_type(h_idx(hi), 2);
            urevent_tmp_idx = find(arrayfun(@(x) ~isempty(x.urevent) && x.urevent(1) == urevent_tmp, EEG_set.event));
            if ~isempty(urevent_tmp_idx)
                stand_latency = EEG_set.event(urevent_tmp_idx).latency;
                start_latency = stand_latency;
                end_latency = stand_latency + 900;
                if EEG_set.event(urevent_tmp_idx + 1).type(1) == 'b'
                    if end_latency > EEG_set.event(urevent_tmp_idx + 1).latency
                        end_latency = EEG_set.event(urevent_tmp_idx + 1).latency;
                    end
                end
                erp_latency{ti, hi} = [start_latency, end_latency];
            end
        end
    end

    % whole Trial
    mean_offset_this_epoch = NaN(Ntrial, Nregions);
    mean_exponent_this_epoch = NaN(Ntrial, Nregions);
    mean_pow_f0_this_epoch = NaN(Ntrial, Nregions);

    mean_theta_this_epoch = NaN(Ntrial, Nregions);
    mean_alpha_this_epoch = NaN(Ntrial, Nregions);
    mean_beta_this_epoch = NaN(Ntrial, Nregions);
    mean_gamma_this_epoch = NaN(Ntrial, Nregions);
    for e1 = 1:size(erp_latency, 1)
        disp([num2str(e1)])
        if length(find(cellfun(@(x) ~isempty(x), {erp_latency{e1, :}}, 'UniformOutput', true))) == 0
            continue
        else
            for e2 = 1:size(erp_latency, 2)
                idx_tmp = erp_latency{e1, e2};
                if isempty(idx_tmp)
                    continue
                else
                    if (e1 == 1) && (idx_tmp(1) < 0)
                        start_idx = 0.5;
                    else
                        start_idx = idx_tmp(1);
                        break
                    end
                end
            end

            for e22 = flip(e2 + 1:size(erp_latency, 2))
                idx_tmp = erp_latency{e1, e22};
                if isempty(idx_tmp)
                    continue
                else
                    end_idx = idx_tmp(2);
                    break
                end
            end
            pop_tmp = T.popped(e1 + 1);
            pumps_tmp = T.nPumps(e1 + 1);
            if (pop_tmp{1}(1) == 'T') && (pumps_tmp == e22)
                for e22_pop = flip(e2 + 1:e22 - 1)
                    idx_tmp = erp_latency{e1, e22_pop};
                    if isempty(idx_tmp)
                        continue
                    else
                        end_idx = idx_tmp(2);
                        break
                    end
                end
            end
            if start_idx > end_idx
                continue
            else
                t_start_sec = start_idx / fs; t_end_sec = end_idx / fs; 
                idx_range = find(t_grid >= t_start_sec & t_grid <= t_end_sec);
                fprintf('Number of time points including segment1 : %d \n', length(idx_range));
                disp(t_grid(idx_range));   % Inspect the actual time points selected

                mean_offset_this_epoch_tmp   = mean(offset_full(:, idx_range), 2, 'omitnan');
                mean_exponent_this_epoch_tmp = mean(exponent_full(:, idx_range), 2, 'omitnan');
                mean_pow_f0_this_epoch_tmp = mean(pow_f0_full(:, idx_range), 2, 'omitnan');

                mean_theta_this_epoch_tmp = mean(band_power_full.theta(:, idx_range), 2, 'omitnan');
                mean_alpha_this_epoch_tmp = mean(band_power_full.alpha(:, idx_range), 2, 'omitnan');
                mean_beta_this_epoch_tmp  = mean(band_power_full.beta(:, idx_range),  2, 'omitnan');
                mean_gamma_this_epoch_tmp = mean(band_power_full.gamma(:, idx_range), 2, 'omitnan');

                mean_offset_this_epoch(e1, :) = mean_offset_this_epoch_tmp;
                mean_exponent_this_epoch(e1, :) = mean_exponent_this_epoch_tmp;
                mean_pow_f0_this_epoch(e1, :) = mean_pow_f0_this_epoch_tmp;

                mean_theta_this_epoch(e1, :) = mean_theta_this_epoch_tmp;
                mean_alpha_this_epoch(e1, :) = mean_alpha_this_epoch_tmp;
                mean_beta_this_epoch(e1, :) = mean_beta_this_epoch_tmp;
                mean_gamma_this_epoch(e1, :) = mean_gamma_this_epoch_tmp;
            end
        end
    end
    save(fullfile(result_folder, sprintf('%s_fr_%d_%d.mat', subj, freq_range(1), freq_range(2))), ...
        'mean_offset_this_epoch', 'mean_exponent_this_epoch', 'mean_pow_f0_this_epoch', ...
        'mean_theta_this_epoch', 'mean_alpha_this_epoch', 'mean_beta_this_epoch', 'mean_gamma_this_epoch')
end
%%
ln = 'beUp0dcsr';
an = 'efegc2';
params_est = readtable(fullfile(root_path, 'results', 'behav', 'bart', 'est', ...
                                            sprintf('bart_%s_%s.csv', ln, an)));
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

% Only trials where pop == FALSE
idx_no_pop = preproc_data.pop == "FALSE";

AMP = splitapply(@mean, preproc_data.npumps(idx_no_pop), G(idx_no_pop));
VAR = splitapply(@var,  preproc_data.npumps(idx_no_pop), G(idx_no_pop));
AVPAMP = VAR ./ AMP;

NMP = splitapply(@unique, preproc_data.nmax_pumps, G);
PFMP = nan(nSubj,1);

for i = 1:nSubj
    data = preproc_data(G==i,:);
    idx = find(data.pop=="TRUE") + 1;
    idx(idx > height(data)) = [];   % Exclude if popped on the last trial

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
params_est_sorted_resid_valid(no_trigger_idx1, :) = [];    % (35 x 9)

phase_ord = readtable(fullfile(root_path, 'data', 'survey', 'phase_ord.csv'));
phase_ord(20, :) = [];   % N113_004_bart.csv
phase_ord(no_trigger_idx1, :) = [];

%
mean_offset = []; mean_exponent = []; mean_pow_f0 = [];
mean_theta = []; mean_alpha = []; mean_beta = []; mean_gamma = [];
for si = 1:numel(subjects)
    subj = subjects{si};
    load(fullfile(result_folder, sprintf('%s_fr_%d_%d.mat', subj, freq_range(1), freq_range(2))), ...
        'mean_offset_this_epoch', 'mean_exponent_this_epoch', 'mean_pow_f0_this_epoch', ...
        'mean_theta_this_epoch', 'mean_alpha_this_epoch', 'mean_beta_this_epoch', 'mean_gamma_this_epoch')
    mean_offset_indi = nanmean(mean_offset_this_epoch, 1);
    mean_exponent_indi = nanmean(mean_exponent_this_epoch, 1);
    mean_pow_f0_indi = nanmean(mean_pow_f0_this_epoch, 1);
    mean_offset = [mean_offset; mean_offset_indi(sort_idx)];
    mean_exponent = [mean_exponent; mean_exponent_indi(sort_idx)];
    mean_pow_f0 = [mean_pow_f0; mean_pow_f0_indi(sort_idx)];

    mean_theta_indi = nanmean(mean_theta_this_epoch, 1);
    mean_alpha_indi = nanmean(mean_alpha_this_epoch, 1);
    mean_beta_indi = nanmean(mean_beta_this_epoch, 1);
    mean_gamma_indi = nanmean(mean_gamma_this_epoch, 1);
    mean_theta = [mean_theta; mean_theta_indi(sort_idx)];
    mean_alpha = [mean_alpha; mean_alpha_indi(sort_idx)];
    mean_beta = [mean_beta; mean_beta_indi(sort_idx)];
    mean_gamma = [mean_gamma; mean_gamma_indi(sort_idx)];
end
%%
mark = 1; y_var_type = 3;
if y_var_type == 1
    table_t = array2table(mean_exponent, 'VariableNames', target_labels);
    save_name = 'exp';
elseif y_var_type == 2
    table_t = array2table(mean_offset, 'VariableNames', target_labels);
    save_name = 'off';
elseif y_var_type == 3
    table_t = array2table(mean_pow_f0, 'VariableNames', target_labels);
    save_name = 'f0';
end
table_t = [table_t, params_est_sorted_resid_valid, phase_ord(:, {'phase1', 'ID'})];
table_t.ID = extractBefore(string(table_t.ID), '_');
table_t_valid = rmmissing(table_t);

thres = 0.05;
par_r_values = []; par_p_values = []; par_q_values = [];
for pi = 1:size(params_est_sorted_resid_valid, 2)
    par_r_values_tmp = []; par_p_values_tmp = [];
    bpi = params_est_sorted_resid_valid.Properties.VariableNames(pi);
    disp(bpi{1})
    for roi = 1:Nregions
        y_var = target_labels{roi};
        formula = sprintf('%s ~ %s + (1|ID)', y_var, bpi{1});
        table_valid_tmp = table_t_valid(:, {y_var, bpi{1}, 'ID'});
        table_valid_tmp{:, {y_var, bpi{1}}} = zscore(table_valid_tmp{:, {y_var, bpi{1}}});
        model = fitlme(table_valid_tmp, formula, 'FitMethod', 'REML', 'Optimizer', 'quasinewton');

        coefTbl = model.Coefficients;
        coefTbl = coefTbl(strcmp(coefTbl.Name, bpi{1}), :);
        res_table = [coefTbl.Estimate(1), coefTbl.tStat(1), coefTbl.pValue(1)];
        par_p_values_tmp = [par_p_values_tmp, res_table(3)];
        par_r_values_tmp = [par_r_values_tmp, res_table(1)];
    end
    par_q_values_tmp = mafdr(par_p_values_tmp, 'BHFDR', true);
    %par_q_values_tmp = mafdr(par_p_values_tmp);
    par_r_values = [par_r_values; par_r_values_tmp];
    par_p_values = [par_p_values; par_p_values_tmp];
    par_q_values = [par_q_values; par_q_values_tmp];
end

phase_r_values = []; phase_p_values = [];
for roi = 1:Nregions
    y_var = target_labels{roi};
    formula = sprintf('%s ~ phase1 + (1|ID)', y_var);
    table_valid_tmp = table_t_valid(:, {y_var, 'phase1', 'ID'});
    model = fitlme(table_valid_tmp, formula, 'FitMethod', 'REML', 'Optimizer', 'quasinewton');
    p_tmp = model.Coefficients.pValue(2);
    r_tmp = model.Coefficients.Estimate(2);
    phase_r_values = [phase_r_values; r_tmp];
    phase_p_values = [phase_p_values; p_tmp];
end
phase_q_values = mafdr(phase_p_values, 'BHFDR', true);
%phase_q_values = mafdr(phase_p_values);
%
close all
max_lim = max(max(abs(phase_r_values)), max(max(abs(par_r_values))));
cm_lim = [-max_lim, max_lim];
load(fullfile(root_path, 'tools', 'cm.mat'), 'cm')

load(fullfile(root_path, 'tools', 'surfinfo.mat'))
aa = niftiread(fullfile(root_path, 'tools', ['Schaefer2018_100Parcels_', num2str(n_net), 'Networks_order.dlabel.nii']));
aa = squeeze(aa);
ar = aa(32493:end); al = aa(1:32492);
% Plot figures
for pi = 1:size(params_est_sorted_resid_valid, 2)
    bpi = params_est_sorted_resid_valid.Properties.VariableNames(pi);   
    par_r_values_tmp = par_r_values(pi, :);
    par_p_values_tmp = par_p_values(pi, :);
    par_q_values_tmp = par_q_values(pi, :);
    if mark == 1
        par_r_values_tmp(par_p_values_tmp > thres) = 0;
    end
    sig_idx = find(par_p_values_tmp < thres);  

    cr = zeros(size(ar)); cl = zeros(size(al));
    cr(ar ~= 0) = par_r_values_tmp(ar(ar ~= 0));
    cl(al ~= 0) = par_r_values_tmp(al(al ~= 0));

    f = figure('Color', 'w'); f.Position = [2244 501 568 297];
    t = tiledlayout(f, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
    % Surface information
    if isfield(sr, 'data')
        faces_l = sl.data{2}.data + 1;
        verts_l = sl.data{1}.data;

        faces_r = sr.data{2}.data + 1;
        verts_r = sr.data{1}.data;
    else
        faces_l = sl.faces;
        verts_l = sl.vertices;

        faces_r = sr.faces;
        verts_r = sr.vertices;
    end

    % Plot configuration
    faces_all = {faces_l, faces_r, faces_l, faces_r};
    verts_all = {verts_l, verts_r, verts_l, verts_r};
    data_all  = {cl, cr, cl, cr};
    angles    = [-90, 90, -270, 270];

    for i = 1:4
        ax = nexttile(t, i);

        V = verts_all{i};
        F = faces_all{i};
        C = data_all{i};

        % Transpose if vertex coordinates are 3xN
        if size(V,2) ~= 3 && size(V,1) == 3
            V = V';
        end

        % Transpose if face indices are 3xM
        if size(F,2) ~= 3 && size(F,1) == 3
            F = F';
        end

        % Convert color data to a column vector
        C = C(:);

        % Verify dimensions
        assert(size(V,2) == 3, 'Vertices must be N×3');
        assert(size(F,2) == 3, 'Faces must be M×3');
        assert(numel(C) == size(V,1), 'Number of color values must match number of vertices');

        th = trisurf(F, V(:,1), V(:,2), V(:,3), C, 'Parent', ax);

        set(th, 'EdgeColor', 'none');

        axis(ax, 'image');
        axis(ax, 'equal');
        axis(ax, 'off');

        clim(ax, cm_lim);
        view(ax, angles(i), 0);

        material(ax, 'dull');
        camlight(ax, 'headlight');
        lighting(ax, 'gouraud');

        if i == 1 || i == 3
            labels_hemi = al;
        else
            labels_hemi = ar;
        end

        % Select only significant labels in the current hemisphere
        sig_labels_hemi = intersect(sig_idx, unique(labels_hemi(labels_hemi ~= 0)));

        for jj = 1:length(sig_labels_hemi)
            lab = sig_labels_hemi(jj);

            % Vertex mask for this parcel
            mask = (labels_hemi == lab);

            if any(mask)
                % Parcel vertices
                idx = find(mask);

                % Parcel centroid
                centroid = mean(V(idx, :), 1);

                % Actual surface vertex closest to the centroid
                dist = sum((V(idx, :) - centroid).^2, 2);
                [~, nearest_idx] = min(dist);

                star_pos = V(idx(nearest_idx), :);
                %{
                text(ax, star_pos(1), star_pos(2), star_pos(3), '*', ...
                    'Color', 'k', ...
                    'FontSize', 16, ...
                    'FontWeight', 'bold', ...
                    'HorizontalAlignment', 'center', ...
                    'VerticalAlignment', 'middle', ...
                    'Clipping', 'off');
                %}
            end
        end
    end
    colormap(f, cm);
    cb = colorbar(ax);
    cb.Layout.Tile = 'East';
    cb.Orientation = 'vertical'; 

    title(t, sprintf('%s', bpi{1}));
    if mark == 0
        exportgraphics(f, fullfile(root_path, 'results', 'Figures', ...
            sprintf('Figure9_%s_%s.pdf', bpi{1}, save_name)))
        exportgraphics(f, fullfile(root_path, 'results', 'Figures', ...
            sprintf('Figure9_%s_%s.jpg', bpi{1}, save_name)), 'Resolution', 300);
    end    
    par_r_values_tmp(par_q_values_tmp > thres) = 0;
    if sum(par_r_values_tmp) ~= 0
        cr = zeros(size(ar)); cl = zeros(size(al));
        cr(ar ~= 0) = par_r_values_tmp(ar(ar ~= 0));
        cl(al ~= 0) = par_r_values_tmp(al(al ~= 0));

        f = figure('Color', 'w'); f.Position = [2244 501 568 297];
        t = tiledlayout(f, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
        % Surface information
        if isfield(sr, 'data')
            faces_l = sl.data{2}.data + 1;
            verts_l = sl.data{1}.data;

            faces_r = sr.data{2}.data + 1;
            verts_r = sr.data{1}.data;
        else
            faces_l = sl.faces;
            verts_l = sl.vertices;

            faces_r = sr.faces;
            verts_r = sr.vertices;
        end

        % Plot configuration
        faces_all = {faces_l, faces_r, faces_l, faces_r};
        verts_all = {verts_l, verts_r, verts_l, verts_r};
        data_all  = {cl, cr, cl, cr};
        angles    = [-90, 90, -270, 270];

        for i = 1:4
            ax = nexttile(t, i);

            V = verts_all{i};
            F = faces_all{i};
            C = data_all{i};

            if size(V,2) ~= 3 && size(V,1) == 3
                V = V';
            end

            if size(F,2) ~= 3 && size(F,1) == 3
                F = F';
            end

            C = C(:);

            assert(size(V,2) == 3, 'Vertices must be N×3');
            assert(size(F,2) == 3, 'Faces must be M×3');
            assert(numel(C) == size(V,1), 'Number of color values must match number of vertices');

            th = trisurf(F, V(:,1), V(:,2), V(:,3), C, 'Parent', ax);

            set(th, 'EdgeColor', 'none');

            axis(ax, 'image');
            axis(ax, 'equal');
            axis(ax, 'off');

            clim(ax, cm_lim);
            view(ax, angles(i), 0);

            material(ax, 'dull');
            camlight(ax, 'headlight');
            lighting(ax, 'gouraud');

        end
        colormap(f, cm);
        cb = colorbar(ax);
        cb.Layout.Tile = 'East'; %'south';
        cb.Orientation = 'vertical'; %'horizontal';

        title(t, sprintf('%s: q < %s', bpi{1}, num2str(thres)));
    end
end

% Phase
data = phase_r_values;
if mark == 1
    data(phase_p_values > thres) = 0;
end
sig_idx = find(phase_p_values < thres); 

%data(phase_p_values > thres) = 0;
cr = zeros(size(ar)); cl = zeros(size(al));
cr(ar ~= 0) = data(ar(ar ~= 0));
cl(al ~= 0) = data(al(al ~= 0));

f = figure('Color', 'w'); f.Position = [2244 501 568 297];
t = tiledlayout(f, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
% Surface information
if isfield(sr, 'data')
    faces_l = sl.data{2}.data + 1;
    verts_l = sl.data{1}.data;

    faces_r = sr.data{2}.data + 1;
    verts_r = sr.data{1}.data;
else
    faces_l = sl.faces;
    verts_l = sl.vertices;

    faces_r = sr.faces;
    verts_r = sr.vertices;
end

% Plot configuration
faces_all = {faces_l, faces_r, faces_l, faces_r};
verts_all = {verts_l, verts_r, verts_l, verts_r};
data_all  = {cl, cr, cl, cr};
angles    = [-90, 90, -270, 270];

for i = 1:4
    ax = nexttile(t, i);

    V = verts_all{i};
    F = faces_all{i};
    C = data_all{i};

    % Vertex 좌표가 3×N이면 transpose
    if size(V,2) ~= 3 && size(V,1) == 3
        V = V';
    end

    if size(F,2) ~= 3 && size(F,1) == 3
        F = F';
    end

    C = C(:);

    % 크기 확인
    assert(size(V,2) == 3, 'Vertices must be N×3');
    assert(size(F,2) == 3, 'Faces must be M×3');
    assert(numel(C) == size(V,1), 'Number of color values must match number of vertices');

    th = trisurf(F, V(:,1), V(:,2), V(:,3), C, 'Parent', ax);

    set(th, 'EdgeColor', 'none');

    axis(ax, 'image');
    axis(ax, 'equal');
    axis(ax, 'off');

    clim(ax, cm_lim);
    view(ax, angles(i), 0);

    material(ax, 'dull');
    camlight(ax, 'headlight');
    lighting(ax, 'gouraud');
    if i == 1 || i == 3
        labels_hemi = al;
    else
        labels_hemi = ar;
    end

    sig_labels_hemi = intersect(sig_idx, unique(labels_hemi(labels_hemi ~= 0)));
    for jj = 1:length(sig_labels_hemi)
        lab = sig_labels_hemi(jj);

        mask = (labels_hemi == lab);

        if any(mask)
            % Parcel vertices
            idx = find(mask);

            % Parcel centroid
            centroid = mean(V(idx, :), 1);

            dist = sum((V(idx, :) - centroid).^2, 2);
            [~, nearest_idx] = min(dist);

            star_pos = V(idx(nearest_idx), :);
            %{
            text(ax, star_pos(1), star_pos(2), star_pos(3), '*', ...
                'Color', 'k', ...
                'FontSize', 16, ...
                'FontWeight', 'bold', ...
                'HorizontalAlignment', 'center', ...
                'VerticalAlignment', 'middle', ...
                'Clipping', 'off');
            %}
        end
    end

end
colormap(f, cm);
cb = colorbar(ax);
cb.Layout.Tile = 'East';
cb.Orientation = 'vertical'; 

title(t, 'Phase');
if mark == 0
    exportgraphics(f, fullfile(root_path, 'results', 'Figures', ...
            sprintf('Figure9_phase_%s.pdf', save_name)))
    exportgraphics(f, fullfile(root_path, 'results', 'Figures', ...
            sprintf('Figure9_phase_%s.jpg', save_name)), 'Resolution', 300);
end
data(phase_q_values > thres) = 0;
if sum(data) ~= 0
    cr = zeros(size(ar)); cl = zeros(size(al));
    cr(ar ~= 0) = data(ar(ar ~= 0));
    cl(al ~= 0) = data(al(al ~= 0));

    f = figure('Color', 'w'); f.Position = [2244 501 568 297];
    t = tiledlayout(f, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
    % Surface information
    if isfield(sr, 'data')
        faces_l = sl.data{2}.data + 1;
        verts_l = sl.data{1}.data;

        faces_r = sr.data{2}.data + 1;
        verts_r = sr.data{1}.data;
    else
        faces_l = sl.faces;
        verts_l = sl.vertices;

        faces_r = sr.faces;
        verts_r = sr.vertices;
    end

    % Plot configuration
    faces_all = {faces_l, faces_r, faces_l, faces_r};
    verts_all = {verts_l, verts_r, verts_l, verts_r};
    data_all  = {cl, cr, cl, cr};
    angles    = [-90, 90, -270, 270];
    for i = 1:4
        ax = nexttile(t, i);

        V = verts_all{i};
        F = faces_all{i};
        C = data_all{i};

        if size(V,2) ~= 3 && size(V,1) == 3
            V = V';
        end

        if size(F,2) ~= 3 && size(F,1) == 3
            F = F';
        end

        C = C(:);

        assert(size(V,2) == 3, 'Vertices must be N×3');
        assert(size(F,2) == 3, 'Faces must be M×3');
        assert(numel(C) == size(V,1), 'Number of color values must match number of vertices');

        th = trisurf(F, V(:,1), V(:,2), V(:,3), C, 'Parent', ax);

        set(th, 'EdgeColor', 'none');

        axis(ax, 'image');
        axis(ax, 'equal');
        axis(ax, 'off');

        clim(ax, cm_lim);
        view(ax, angles(i), 0);

        material(ax, 'dull');
        camlight(ax, 'headlight');
        lighting(ax, 'gouraud');

    end

    colormap(f, cm);
    cb = colorbar(ax);
    cb.Layout.Tile = 'East'; %'south';
    cb.Orientation = 'vertical'; %'horizontal';

    title(t, sprintf('Phase : q < %s', num2str(thres)));
end