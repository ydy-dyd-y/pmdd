clear
clc
close all
root_path = fileparts(fileparts(pwd));

tool_path = fullfile(root_path, 'tools');
addpath(genpath(fullfile(root_path, 'tools', 'eeglab2024.2', 'functions')));
EEG_path = fullfile(root_path, 'data', 'neuro', 'EEG');
data_path = fullfile(EEG_path, 'Protocol01', 'data', 'Group_analysis');
eeg_cleaned_path = fullfile(EEG_path, 'eeg_cleaned_SE');

fs = 1000; % sampling rate (Hz)
WinLength = 1;
WinOverlap = 50;
WinAverage = 5;
step_sec = WinLength * (1 - WinOverlap/100);
freq_range = [1, 40];

min_output_times = 3;   % ensure at least 3 time points are produced
min_n_raw_windows = WinAverage - 1 + min_output_times;
min_seg_sec = WinLength + (min_n_raw_windows - 1) * step_sec;
fprintf('Required minimum segment length: %.2f s\n', min_seg_sec);
% -> Will be roughly around 4.5 seconds

min_len = min_seg_sec * fs;

no_trigger_idx1 = [24, 28, 29, 30];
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
n_data   = length(subjects);

% timeseries load
source_dat_whole = {}; EEG_dat_whole = {};
%%
for si = 1:n_data
    subj = subjects{si};
    if (si == 20) % N113_04
        continue
    end
    EEG_set = pop_loadset(fullfile(eeg_cleaned_path, [subj, '.set']));
    EEG_dat_whole{end + 1} = EEG_set;

    indi_source_path = fullfile(data_path, subj, 'matrix_scout*.mat');
    indi_files = {dir(indi_source_path).name};
    whole_data = [];
    for fi = indi_files
        tmp = load(fullfile(data_path, subj, fi{1}));
        whole_data = [whole_data, tmp.Value];
    end
    n_roi = size(whole_data, 1);
    bad_seg = EEG_set.etc.badseg;
    data_padding = nan(n_roi, length(bad_seg));
    data_padding(:, ~bad_seg) = abs(whole_data);
    source_dat_whole{end + 1} = data_padding;
end
subjects(20) = [];
Ntrial = 60;  

result_folder = fullfile(root_path, 'results', 'neuro', 'fooof');
if ~exist(result_folder)
    mkdir(result_folder)
end

ncores = 10;
delete(gcp('nocreate'));
pool = parpool('local',ncores);
%%
for si = 1:numel(source_dat_whole)
    subj = subjects{si};
    tic
    data = source_dat_whole{si};
    % Input: data (Nregions x Ntime), fs (sampling rate)
    [Nregions, Ntime] = size(data);

    % Typically, if any single channel is NaN, treat the entire time point as bad
    % (In source localization data, all regions are usually marked NaN at the same time points)
    is_bad = any(isnan(data), 1);   % 1 x Ntime logical
    is_good = ~is_bad;

    % Find start and end indices of good segments
    d = diff([0, is_good, 0]);
    seg_starts = find(d == 1);
    seg_ends   = find(d == -1) - 1;
    seg_lengths = seg_ends - seg_starts + 1;

    % Keep only segments with sufficient length relative to the SPRiNT window (1 s)
    keep = seg_lengths >= min_len;
    seg_starts = seg_starts(keep);
    seg_ends   = seg_ends(keep);

    fprintf('Using %d good segment (%.1f%% of whole data)\n', ...
        length(seg_starts), 100*sum(seg_ends-seg_starts+1)/Ntime);

    % Apply SPRiNT to each segment
    all_results = {};
    override.min_peak_height = 0.45;
    override.freq_range = freq_range;
    parfor s = 1:length(seg_starts)
        seg_data = data(:, seg_starts(s):seg_ends(s));   % Nregions x seg_time
        s_data = SPRiNT_run(seg_data, fs, override);

        % Absolute time offset of this segment (in seconds)
        abs_offset_sec = (seg_starts(s)-1) / fs;

        all_results{s}.s_data = s_data;
        all_results{s}.abs_offset_sec = abs_offset_sec;
    end
    
    total_bins = 0; bins_with_any_peak = 0; max_heights = [];
    for s = 1:length(all_results)
        sd = all_results{s}.s_data;
        for r = 1:Nregions
            chan = sd.SPRiNT.channel(r);
            for t = 1:length(chan.data)
                total_bins = total_bins + 1;
                pk = chan.data(t).peak_params;
                if ~isempty(pk) && ~(size(pk,1)==1 && all(pk==0))
                    bins_with_any_peak = bins_with_any_peak + 1;
                end
                flat = log10(chan.data(t).power_spectrum) - log10(chan.data(t).ap_fit);
                max_heights(end+1) = max(flat);
            end
        end
    end
    fprintf('Out of whole bins (region x time), the ratio of at least one peak being detected: %.2f%%\n', 100*bins_with_any_peak/total_bins);
    bap = 100*bins_with_any_peak/total_bins;

    fprintf('median: %.3f, 90th pct: %.3f\n', median(max_heights), prctile(max_heights,90));
    tmp = [median(max_heights), prctile(max_heights, 90)];
    mh = tmp;
    
    save(fullfile(result_folder, sprintf('%s_fr_%d_%d', subj, freq_range(1), freq_range(2))), 'all_results', 'bap', 'mh', 'Ntime')
    toc
end


