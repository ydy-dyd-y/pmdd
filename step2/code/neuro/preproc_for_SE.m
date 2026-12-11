close all
clear
clc
warning('off', 'all')

% EEG 파일 경로 설정 (BART only)
root_path = fileparts(fileparts(pwd));
addpath(genpath(fullfile(root_path, 'tools', 'eeglab2024.2')));
eeglab;

data_path = fullfile(root_path, 'data', 'neuro', 'EEG', 'eeg_trigger_fill');
files_bart = {dir(fullfile(data_path, 'bart', "N*.set")).name};
eeg_cleaned_path = fullfile(root_path, 'data', 'neuro', 'EEG', 'eeg_cleaned_SE');
if ~exist(eeg_cleaned_path, 'dir'), mkdir(eeg_cleaned_path); end
if ~exist(fullfile(eeg_cleaned_path, 'nocut'), 'dir'), mkdir(fullfile(eeg_cleaned_path, 'nocut')); end

%%
for si = 1:numel(files_bart)
    EEG1 = pop_loadset(fullfile(data_path, 'bart', files_bart{si}));
    EEG1 = pop_select(EEG1, 'point', [EEG1.event(1).latency EEG1.event(end).latency+2000]);

    % preprocessing pipeline
    EEG = pop_chanedit(EEG1, 'lookup', fullfile(root_path, 'tools', 'SynAmps2 Quik-Cap64.DAT'));
    EOKG = pop_select(EEG, 'channel', {'EKG'});

    EEG = pop_select(EEG, 'nochannel', {'M1','M2','EMG','Trigger', 'HEO', 'VEO', 'EKG'});
    % filter ; zero-phase noncausal FIR filter
    EEG = pop_eegfiltnew(EEG, 'locutoff', 0.01, 'minphase',false); 
    EEG = pop_eegfiltnew(EEG, 'hicutoff', 40,'minphase',false);
    oriEEG = EEG;
    
    EEG = clean_flatlines(EEG);
    EEG = clean_channels(EEG, .65, 15, 5, 0.33, 500); % Default parameter from brainbeats(2021)

    badChan = ~ismissing({oriEEG.chanlocs.labels}, {EEG.chanlocs.labels});
    badChan = {oriEEG.chanlocs(badChan).labels};
    EEG = pop_select(EEG,'nochannel', badChan);
    EEG = pop_interp(EEG, oriEEG.chanlocs,'spherical');
    % re-referencing
    EEG = pop_reref(EEG, []); % exclude EOG and EKG channels for re-referencing
    
    thresh_uv = 200;
    bad_samples = any(abs(EEG.data) > thresh_uv, 1);
    
    % Add a small buffer around noisy segments (e.g., ±100 ms / 250 ms) for safe removal
    mask = bad_samples;
    badData = reshape(find(diff([false mask false])), 2, [])';
    badData(:, 2) = badData(:, 2) - 1;
    badSeg = zeros(size(EEG.data, 2), 1);
    if ~isempty(badData)
        % Pad before and after noisy segments with a small buffer (e.g., 100 ms / 250 ms) to remove them safely
        buffer_pts = round(EEG.srate * 0.1); 
        badData(:, 1) = max(1, badData(:, 1) - buffer_pts);
        badData(:, 2) = min(size(EEG.data, 2), badData(:, 2) + buffer_pts);
    
        smallIntervals = (badData(:, 2) - badData(:, 1)) < (EEG.srate * 0.05); % < 50ms 
        badData(smallIntervals, :) = [];
        for i = 1:size(badData, 1)
            badSeg(badData(i, 1):badData(i, 2)) = 1;
        end
    end
    EEG_nocut = EEG;
    EEG = pop_select(EEG,'nopoint',badData);
    EOKG = pop_select(EOKG, 'nopoint', badData);

    EEG = pop_reref(EEG, []);
    
    dataRank = sum(eig(cov(double(EEG.data(:,:)'))) > 1E-7);
    
    EEG = pop_runica(EEG,'icatype','picard','maxiter',500,'mode','standard', 'pca',dataRank);
    EEG = pop_iclabel(EEG,'default');
    %eeglab redraw;
    EEG = pop_icflag(EEG, [NaN NaN; .9 1; .9 1; .9 1; .9 1; .9 1; .9 1]);
    
    badComp = find(EEG.reject.gcompreject);
    EEG = pop_subcomp(EEG, badComp, 0);

    EEG = eeg_checkset(EEG);
    EEG.etc.badseg = badSeg;
    pop_saveset(EEG, 'filename', fullfile(eeg_cleaned_path, files_bart{si}));
    
    % Need for the padded source estimation time series
    EEG_nocut.icawinv = EEG.icawinv;
    EEG_nocut.icasphere = EEG.icasphere;
    EEG_nocut.icaweights = EEG.icaweights;
    EEG_nocut.icachansind = EEG.icachansind;
    EEG_nocut.reject = EEG.reject; EEG_nocut.saved = EEG.saved;
    
    data_padding = EEG_nocut.data;
    data_padding(:, ~badSeg) = EEG.data;
    EEG_nocut.data = data_padding;

    EEG = eeg_checkset(EEG_nocut);
    EEG.etc.badseg = badSeg;
    pop_saveset(EEG, 'filename', fullfile(eeg_cleaned_path, 'nocut', files_bart{si}));
end
