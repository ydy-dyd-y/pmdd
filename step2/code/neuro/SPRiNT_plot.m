clear
clc
close all
root_path = fileparts(fileparts(pwd));

tool_path = fullfile(root_path, 'tools');
addpath(genpath(fullfile(root_path, 'tools', 'eeglab2024.2', 'functions')));
EEG_path = fullfile(root_path, 'data', 'neuro', 'EEG');
data_path = fullfile(EEG_path, 'Protocol01', 'data', 'Group_analysis');
eeg_cleaned_path = fullfile(EEG_path, 'eeg_cleaned_SE');
eeg_padded_path = fullfile(EEG_path, 'eeg_cleaned_CNV_BART');

addpath(fullfile(tool_path, 'fieldtrip-20260911', 'external', 'spm8'))
addpath(fullfile(tool_path, 'toolbox-master'))
rmpath(genpath('/home/users/dayoung/pmdd/step2/tools/fieldtrip-20260911'));

fs = 1000; % sampling rate (Hz)
WinLength = 1;
WinOverlap = 50;
WinAverage = 5;
step_sec = WinLength * (1 - WinOverlap/100);
freq_range = [2, 40];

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

subjects = {dir(fullfile(data_path, "N*")).name};
subjects(20) = [];
n_data   = length(subjects);
Ntrial = 60;   %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%
no_trigger_idx1 = [24, 28, 29, 30];
subjects(no_trigger_idx1) = [];

result_folder = fullfile(root_path, 'results', 'neuro', 'ap');

%%
bands = struct('theta', [4 8], 'alpha', [8 12], 'beta', [13 30], 'gamma', [30 45]);
band_names = fieldnames(bands);
original_psd_whole = {};
model_psd_whole = {};
aper_psd_whole = {};

exponent_whole = {};
offset_whole = {};
pow_f0_whole = {};
for si = 1:numel(subjects)
    subj = subjects{si};
    load(fullfile(root_path, 'results', 'neuro', 'fooof', ...
        sprintf('%s_fr_%d_%d', subj, freq_range(1), freq_range(2))), ...
        'all_results', 'bap', 'mh', 'Ntime')
    Nregions = numel(all_results{1, 1}.s_data.SPRiNT.channel);
    freqs = all_results{1, 1}.s_data.SPRiNT.freqs(:);
    f0 = 10^(mean(log10(freqs)));            % 약 16.9 Hz

    EEG_set = pop_loadset(fullfile(eeg_padded_path, [subj, '.set']));

    total_dur_sec = (Ntime - 1) / fs;
    t_grid = 0:step_sec:total_dur_sec;   % 전체 데이터 길이를 커버하는 공통 그리드
    nT = length(t_grid);

    % 1. Region별로 저장할 빈 배열 준비 (NaN으로 초기화)
    exponent_full = nan(Nregions, nT);
    offset_full   = nan(Nregions, nT);
    pow_f0_full   = nan(Nregions, nT);

    original_psd_full = nan(Nregions, nT, length(freqs));
    aper_psd_full = nan(Nregions, nT, length(freqs));
    model_psd_full = nan(Nregions, nT, length(freqs));

    band_power_full = struct();
    for b = 1:length(band_names)
        band_power_full.(band_names{b}) = nan(Nregions, nT);
    end
    % 2. 각 segment 결과를 그리드에 꽂아넣기
    for s = 1:length(all_results)
        sd = all_results{s}.s_data;
        sp = sd.SPRiNT;
        
        offset_sec = all_results{s}.abs_offset_sec;
        disp(sprintf('segment %d starts at %f s', s, offset_sec))
        for r = 1:Nregions
            chan = sp.channel(r);
            n_tbins = length(chan.aperiodics);
            for t = 1:n_tbins
                abs_t = chan.aperiodics(t).time + offset_sec;   % 절대 시간(초)

                % finding the closest grid index
                [~, grid_idx] = min(abs(t_grid - abs_t));
                disp(sprintf('%d-th bin align to %d-th grid', t, grid_idx))

                % 혹시 그리드 간격보다 많이 벗어나면 (설계상 거의 없어야 함) 건너뛰기
                if abs(t_grid(grid_idx) - abs_t) > step_sec/2 + 1e-6
                    continue
                end
                exponent_tmp = chan.aperiodics(t).exponent;
                offset_tmp = chan.aperiodics(t).offset;
                pow_f0_tmp = offset_tmp - exponent_tmp .* log10(f0);

                exponent_full(r, grid_idx) = exponent_tmp;
                offset_full(r, grid_idx) = offset_tmp;
                pow_f0_full(r, grid_idx) = pow_f0_tmp;

                original_psd_tmp = squeeze(sp.channel(r).data(t).power_spectrum); % Original spectrum
                model_psd_tmp = squeeze(sp.SPRiNT_models(r, t, :));   % SPRiNT fitted model
                aper_psd_tmp = squeeze(sp.aperiodic_models(r, t, :));   % Aperiodic component

                original_psd_full(r, grid_idx, :) = original_psd_tmp;
                model_psd_full(r, grid_idx, :) = model_psd_tmp;
                aper_psd_full(r, grid_idx, :) = aper_psd_tmp;

                % 이 시간 bin에서 검출된 peak들 중 각 band에 해당하는 것 찾기
                pk = chan.data(t).peak_params;   % [center_freq, power, bandwidth]
                if isempty(pk) || (size(pk,1)==1 && all(pk==0))
                    continue   % 이 시간엔 peak이 하나도 없음 -> band power는 NaN 유지
                end

                for b = 1:length(band_names)
                    frange = bands.(band_names{b});
                    in_band = pk(:,1) >= frange(1) & pk(:,1) <= frange(2);
                    if any(in_band)
                        % 여러 peak이 걸리면 가장 강한(진폭 큰) 것 선택
                        band_power_full.(band_names{b})(r, grid_idx) = max(pk(in_band, 2));
                    end
                    % in_band가 하나도 없으면 -> 그 band엔 oscillation 없음 -> NaN 유지
                    % (이걸 "파워 0"으로 볼지 "결측"으로 볼지는 연구 설계에 따라 결정)
                end
            end
        end
    end

    ID = subj(1:5); sess = subj(6:end);
    csv_file_name = [ID, sprintf('%03d', str2num(sess)), '_bart.csv'];
    T = readtable(fullfile(root_path, 'data', 'behav', 'bart', 'unprocessed', csv_file_name));
    Ntrial_indi = max(T.trials_thisN) + 1;

    trigger_type = {EEG_set.event.type};
    trigger_type = str2double(trigger_type);
    trigger_type = trigger_type(~isnan(trigger_type))';  % 2. NaN이 아닌(숫자 형태였던) 값만 필터링
    trigger_type = [trigger_type, linspace(1, length(trigger_type), length(trigger_type))', zeros(length(trigger_type), 1)];

    % trial number encode in 3rd column of trigger_type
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

    mean_original_psd_this_epoch = NaN(Ntrial, Nregions, length(freqs));
    mean_model_psd_this_epoch = NaN(Ntrial, Nregions, length(freqs));
    mean_aper_psd_this_epoch = NaN(Ntrial, Nregions, length(freqs));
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
                t_start_sec = start_idx / fs;   % 18.233
                t_end_sec   = end_idx / fs;   % 18.733
                idx_range = find(t_grid >= t_start_sec & t_grid <= t_end_sec);
                fprintf('Number of time points including segment1 : %d \n', length(idx_range));
                disp(t_grid(idx_range));   % 실제로 뽑힌 시간점들 확인

                mean_offset_this_epoch_tmp   = mean(offset_full(:, idx_range), 2, 'omitnan');
                mean_exponent_this_epoch_tmp = mean(exponent_full(:, idx_range), 2, 'omitnan');
                mean_pow_f0_this_epoch_tmp   = mean(pow_f0_full(:, idx_range), 2, 'omitnan');

                mean_theta_this_epoch_tmp = mean(band_power_full.theta(:, idx_range), 2, 'omitnan');
                mean_alpha_this_epoch_tmp = mean(band_power_full.alpha(:, idx_range), 2, 'omitnan');
                mean_beta_this_epoch_tmp  = mean(band_power_full.beta(:, idx_range),  2, 'omitnan');
                mean_gamma_this_epoch_tmp = mean(band_power_full.gamma(:, idx_range), 2, 'omitnan');
                
                mean_offset_this_epoch(e1, :)   = mean_offset_this_epoch_tmp;
                mean_exponent_this_epoch(e1, :) = mean_exponent_this_epoch_tmp;
                mean_pow_f0_this_epoch(e1, :)   = mean_pow_f0_this_epoch_tmp;

                mean_theta_this_epoch(e1, :) = mean_theta_this_epoch_tmp;
                mean_alpha_this_epoch(e1, :) = mean_alpha_this_epoch_tmp;
                mean_beta_this_epoch(e1, :)  = mean_beta_this_epoch_tmp;
                mean_gamma_this_epoch(e1, :) = mean_gamma_this_epoch_tmp;

                mean_original_psd_this_epoch_tmp = mean(original_psd_full(:, idx_range, :), 2, 'omitnan');
                mean_model_psd_this_epoch_tmp    = mean(model_psd_full(:, idx_range, :), 2, 'omitnan');
                mean_aper_psd_this_epoch_tmp     = mean(aper_psd_full(:, idx_range, :), 2, 'omitnan');

                mean_original_psd_this_epoch(e1, :, :) = mean_original_psd_this_epoch_tmp;
                mean_model_psd_this_epoch(e1, :, :)    = mean_model_psd_this_epoch_tmp;
                mean_aper_psd_this_epoch(e1, :, :)     = mean_aper_psd_this_epoch_tmp;
            end
        end
    end
    original_psd_whole{si} = mean_original_psd_this_epoch;
    model_psd_whole{si} = mean_model_psd_this_epoch;
    aper_psd_whole{si} = mean_aper_psd_this_epoch;

    exponent_whole{si} = mean_exponent_this_epoch;
    offset_whole{si} = mean_offset_this_epoch;
end
%%
%{
ch_idx = 1;       % Channel index
t_idx = 20;       % Time index
% Original spectrum
original_psd = squeeze(sp.channel(ch_idx).data(t_idx).power_spectrum);
% SPRiNT fitted model
model_psd = squeeze(sp.SPRiNT_models(ch_idx, t_idx, :));
% Aperiodic component
aper_psd = squeeze(sp.aperiodic_models(ch_idx, t_idx, :));
% Peak component
peak_psd = squeeze(sp.peak_models(ch_idx, t_idx, :));
figure;
hold on;
plot(freqs, original_psd, 'k-', 'LineWidth', 1.5);
plot(freqs, model_psd, 'r-', 'LineWidth', 2);
plot(freqs, aper_psd, 'b--', 'LineWidth', 2);
%plot(freqs, peak_psd, 'g:', 'LineWidth', 1.5);
xlabel('Frequency (Hz)');
ylabel('Power');
%legend('Full SPRiNT model', 'Aperiodic', 'Peaks');
legend('Original PSD', 'SPRiNT model', 'Aperiodic fit');
title(sprintf('SPRiNT spectrum at time index %d', t_idx));
grid on;
%}
%%
figure;
ncols = 7;
nrows = fix(length(subjects) / ncols);

for si = 1:numel(subjects)
    subj = subjects{si};
        load(fullfile(result_folder, sprintf('%s_fr_%d_%d.mat', subj, freq_range(1), freq_range(2))), ...
        'offset_pump_all', 'exponent_pump_all', 'pow_f0_pump_all')
   
    mean_offset_pump_all = squeeze(nanmean(offset_pump_all, 1));
    mean_exponent_pump_all = squeeze(nanmean(exponent_pump_all, 1));
    
    roi_i = 1;
    %plot(mean_exponent_pump_all(1:10, roi_i));
    subplot(nrows, ncols, si)
    plot(mean_exponent_pump_all(1:10, :))
end