%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%% MATLAB script to demonstrate how to use surface eigenmodes to analyze fMRI data. 

%%% NOTE 1: The script can also be used to analyze fMRI data using other
%%%         types of surface eigenmodes (e.g., connectome eigenmodes). 
%%%         Just change the eigenmodes variable below. However, make sure
%%%         that the variable is an array of size [number of vertices x number of modes]. 
%%% Original: James Pang, Monash University, 2022 eigenmode_analysis.m
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
clear
clc
close all
% Load relevant repository MATLAB functions
code_path = fileparts(pwd);
root_path = fileparts(code_path);
data_path = fullfile(root_path, 'data', 'neuro', 'eigenmode');
addpath(genpath(fullfile(root_path, 'tools', 'eigenmode_matlab')));

surface_interest = 'fsLR_32k';
mesh_interest = 'midthickness';
num_modes = 200; 

%% Load cortex mask
for hemisphere = {'lh', 'rh'}
    % Load example single-subject rfMRI time series data
    tmp = load(fullfile(root_path, 'data', 'neuro', 'fMRI', sprintf('%s_rest_ts_voxel.mat', hemisphere{1})));
    data_to_reconstruct_cell = tmp.data_to_reconstruct_cell;
    subj_id_ls = tmp.subj_id_ls;

    hem = upper(hemisphere{1}(1));
    cortex = dlmread(fullfile(data_path, "templates", sprintf('%s_cortex-%s_mask.txt', surface_interest, hemisphere{1})));
    cortex_ind = find(cortex);
    
    % Load 50 fsLR_32k template midthickness surface eigenmodes
    eigenmodes = dlmread(fullfile(data_path, "templates", sprintf('fsLR_32k_midthickness-%s_emode_%i.txt', hemisphere{1}, num_modes)));  % (cortex x num_modes)
    if size(eigenmodes, 1) > length(cortex_ind)
        eigenmodes = eigenmodes(cortex_ind, :);
    end
    basis = eigenmodes(:, 1:num_modes);
    Ndata = numel(data_to_reconstruct_cell);
    save_folder = fullfile(data_path, 'surface');
    if ~exist(save_folder)
        mkdir(save_folder)
    end

    % Calculate reconstruction beta coefficients using 1 to num_modes eigenmodes
    for ii = 1:Ndata
        disp(['data ', num2str(ii)])
        data_to_reconstruct = data_to_reconstruct_cell{ii};
        disp(sum(sum(isnan(data_to_reconstruct(cortex_ind, :)))))
        subj_id = subj_id_ls(ii);
        subj_idx = find(subj_id_ls == subj_id);
        ssi = find(subj_idx == ii);
        if ssi == 1
            recon_beta_cell = {}; data_i = 1;
        end
        recon_beta = calc_eigendecomposition(data_to_reconstruct(cortex_ind, :), basis, 'matrix2');
        recon_beta_cell{data_i} = recon_beta;
        
        if ssi == length(subj_idx)
            file_name = sprintf('T_subj_%02d_recon_beta_%s_emode_%d.mat', subj_id, hem, num_modes);
            save(fullfile(save_folder, file_name), 'recon_beta_cell')
        end
        data_i = data_i + 1;
    end
end
