% First code in EEG processing ; generate 'eeg_tigger_fill' folder will be
% used in eeg_preproc.m
clear
clc
root_path = fileparts(fileparts(pwd));
addpath(genpath(fullfile(root_path, 'tools', 'eeglab2024.2')));
eeglab;

% EEG 파일 경로 설정
data_path = fullfile(root_path, 'data', 'neuro', 'EEG');
files_bart = {dir(fullfile(data_path, 'eeg_raw', 'bart', "N*.cnt")).name};
files_4arm = {dir(fullfile(data_path, 'eeg_raw', '4arm', "N*.cnt")).name};
task_ord_type = {'relo', 'lore'};

%% bart
if ~exist(fullfile(data_path, 'eeg_trigger_fill', 'bart'), 'dir')
    mkdir(fullfile(data_path, 'eeg_trigger_fill', 'bart'))
else
    disp('Folder is already exist')
end
%%
for si = 1:numel(files_bart)  %% N027_02가 빠진 상태라 39개
    %%
    ID = extractBefore(files_4arm{si}, '4arm_');
    sess = extractBetween(files_4arm{si}, '4arm_', '.cnt');
    sess = sess{1};
    EEG_bart = pop_loadcnt(fullfile(data_path, 'eeg_raw', 'bart', files_bart{si}), 'dataformat', 'auto', 'memmapfile', '');
    
    ti_1 = 1;
    if ismember(si, [24, 28:30])  % bart trigger 잘 안찍힌 사람들
        if EEG_bart.event(1).type == 1
            trigger_latency = [EEG_bart.event(1).latency];
            trigger_type = [1];
        else
            % N164_04 같은 경우에 1이 세번째에서야 나옴 (ti_1 = 3). 여기선 else문으로 가긴하지만
            find_1 = 0;
            while find_1 == 0
                if EEG_bart.event(ti_1).type == 1
                    find_1 = 1;
                else
                    ti_1 = ti_1 + 1;
                end
            end
            trigger_latency = [EEG_bart.event(ti_1).latency];
            trigger_type = [1];
        end
        csv_file_name = [ID, sprintf('%03d', str2num(sess)), '_bart.csv'];
        T = readtable(fullfile(root_path, 'data', 'behav', 'bart', 'unprocessed',  csv_file_name));
        Ntrial = max(T.trials_thisN) + 1;
        
        for ti = 1:Ntrial
            % Balloon present (pump 0)
            trigger_type = [trigger_type; 254];
            if ti == 1
                %try
                %    trigger_latency = [trigger_latency; EEG_bart.event(ti_1 + 1).latency];
                %catch
                    % trigger가 1만 찍히고 없는 경우
                    trigger_latency = [trigger_latency; EEG_bart.event(ti_1).latency + 3];
                %end
            else
                trigger_latency = [trigger_latency; balloon_present_time + round((T.reminderMsg_started(ti + 1) - T.reminderMsg_started(ti)) * 1000)];

                % fixation time (or end message stop time)
                end_idx = length(trigger_type);
                trigger_type = [trigger_type(1:end_idx - 1); 247; trigger_type(end_idx)];
                trigger_latency = [trigger_latency(1:end_idx - 1); trigger_latency(end) - round((T.reminderMsg_started(ti + 1) - T.text_4_started(ti)) * 1000); trigger_latency(end_idx)];
            end
            balloon_present_time = trigger_latency(end);
            %
            npumps = T.nPumps(1 + ti);
            for np = 1:npumps
                trigger_type = [trigger_type; 254];
                trigger_latency = [trigger_latency; trigger_latency(end) + 1100];
            end
            tmp = T.popped(ti + 1); tmp = tmp{1}(1);
            if tmp == 'T'
                trigger_type = [trigger_type(1:length(trigger_type) - 1); 253];
                trigger_latency = trigger_latency(1:length(trigger_latency) - 1);
            elseif tmp == 'F'
                trigger_type = [trigger_type; 251];
            end
            trigger_latency = [trigger_latency; trigger_latency(end) + 10];
        end
    elseif ismember(si, [25, 31:39])
        if si == 25
            trigger_latency = [EEG_bart.event(1).latency - 2000, EEG_bart.event(find(ismember([EEG_bart.event.type], [8; 1]))).latency]';
            trigger_type = [0 EEG_bart.event(find(ismember([EEG_bart.event.type] , [8; 1]))).type]';
        else
            trigger_latency = [EEG_bart.event(1).latency - 2000, EEG_bart.event(find(ismember([EEG_bart.event.type], [247; 1]))).latency]';
            trigger_type = [0 EEG_bart.event(find(ismember([EEG_bart.event.type] , [247; 1]))).type]';
        end
        csv_file_name = [ID, sprintf('%03d', str2num(sess)), '_bart.csv'];
        T = readtable(fullfile(root_path, 'data', 'behav', 'bart', 'unprocessed', csv_file_name)); %, 'FileType', 'text');
        popped = T.popped(2:61);
        %ti = 1;  %remove for final version
        for i = 1:length(trigger_type)
            if trigger_type(i) == 8
                trigger_type(i) = 247;
            elseif trigger_type(i) == 1
                trigger_type(i) = 254;
            elseif trigger_type(i) == 0
                trigger_type(i) = 1;
            end
            %{ 
            %remove for final version
            if trigger_type(i) == 247
                if trigger_type(i - 1) == 254
                    disp(['Trial : ', num2str(ti)])
                    if strcmp(popped{ti}, 'True')
                        trigger_type(i - 1) = 253;
                    elseif strcmp(popped{ti}, 'False')
                        trigger_type(i - 1) = 251;
                    end
                    ti = ti + 1;
                end
            end
            %}
        end
    else
        if EEG_bart.event(1).type ~= 1
            % N164_04 같은 경우에 1이 세번째에서야 나옴 (ti_1 = 3). 여기선 else문으로 가긴하지만
            find_1 = 0;
            while find_1 == 0
                if EEG_bart.event(ti_1).type == 1
                    find_1 = 1;
                else
                    ti_1 = ti_1 + 1;
                end
            end
        end
        % trigger point가 잘 찍힌 사람들은 있는 trigger point 재정비해서 쓰기
        trigger_latency = [EEG_bart.event(ti_1).latency, EEG_bart.event(find(ismember([EEG_bart.event.type], [247; 251; 253; 254]))).latency]';
        trigger_type = [1; [EEG_bart.event(find(ismember([EEG_bart.event.type] , [247; 251; 253; 254]))).type]'];
    end

    if ~issorted(trigger_latency)
        error([ID, sess, ' is not sorted.'])
    end
    
    event_struct = arrayfun(@(d,l) struct('type',d,'latency',l), trigger_type, trigger_latency);
    EEG_bart.urevent = event_struct;

    %event_struct = arrayfun(@(d,l,w) struct('type',d,'latency',l,'urevent',w), trigger_type, trigger_latency, linspace(ti_1, length(trigger_type) + ti_1 - 1, length(trigger_type))');
    event_struct = arrayfun(@(d,l,w) struct('type',d,'latency',l,'urevent',w), trigger_type, trigger_latency, linspace(1, length(trigger_type), length(trigger_type))');
    EEG_bart.event = event_struct;

    pop_saveset(EEG_bart, 'filename', fullfile(data_path, 'eeg_trigger_fill', 'bart', [ID, sess, '.set']));
    
end

%% N027_02
ID = 'N027_';
sess = '02';
ti_1 = 1;
find_1 = 0;
while find_1 == 0
    if EEG_bart.event(ti_1).type == 1
        find_1 = 1;
    else
        ti_1 = ti_1 + 1;
    end
end
EEG_whole = pop_loadcnt(fullfile(data_path, 'eeg_raw', 'mix', [ID, 'bart_4arm_', sess, '.cnt']), 'dataformat', 'auto', 'memmapfile', '');
bart_end = 1283;  % 255 / 905101 -> 이 다음 1284는 255 905102임
EEG_bart_event = EEG_whole.event(1:bart_end);
%%
trigger_latency = [EEG_bart_event(ti_1).latency, EEG_bart_event(find(ismember([EEG_bart_event.type], [247; 251; 253; 254]))).latency]';
trigger_type = [1; [EEG_bart_event(find(ismember([EEG_bart_event.type] , [247; 251; 253; 254]))).type]'];

event_struct = arrayfun(@(d,l) struct('type',d,'latency',l), trigger_type, trigger_latency);
EEG_bart = EEG_whole;
EEG_bart.urevent = event_struct;

event_struct = arrayfun(@(d,l,w) struct('type',d,'latency',l,'urevent',w), trigger_type, trigger_latency, linspace(1, length(trigger_type), length(trigger_type))');
EEG_bart.event = event_struct;

EEG_bart.pnts = EEG_whole.event(bart_end).latency;  % 905101
EEG_bart.times = EEG_bart.times(1:EEG_bart.pnts);
EEG_bart.xmax = EEG_bart.pnts / 1000 - 0.001;
EEG_bart.data = EEG_bart.data(:, 1:EEG_bart.pnts);

pop_saveset(EEG_bart, 'filename', fullfile(data_path, 'eeg_trigger_fill', 'bart', [ID, sess, '.set']));

%% 확인코드
trigger_type_first_rm = trigger_type(2:end);
actual = [[EEG_bart.event(find(ismember([EEG_bart.event.type] , unique(trigger_type_first_rm)))).type]', [EEG_bart.event(find(ismember([EEG_bart.event.type], unique(trigger_type_first_rm)))).latency]'];
reconstruct = [trigger_type_first_rm, trigger_latency(2:end)];
