function [summary,trials,outDir] = testFiveMethodsNoise3Levels(seeds,icoaOptions,outDir)
% TESTFIVEMETHODSNOISE3LEVELS
% Paired, 10-repeat comparison of M0--M4 at three measurement-noise levels.
% Intended to match the ORIGINAL runNoiseSensitivity experiment's robot/
% axis-perturbation defaults. It does NOT inject an additional MDH offset.
%
% Noise levels [translation SD (mm), rotation SD (deg)]:
%   Low    0.02 / 0.01
%   Medium 0.10 / 0.03
%   High   0.50 / 0.05
%
% Inputs:
%   seeds       : 10 distinct nonnegative integer seeds, default 42:51
%   icoaOptions : struct for M3, default point_free_y / 40 / 200 / 2
%   outDir      : NEW output directory; no old result directory is touched
%
% Outputs:
%   trials.csv       : 150 method-level rows (3 noise x 10 trials x 5 methods)
%   summary.csv      : 15 rows, mean/std across independent calibration trials
%   M3_diagnostics.csv: per-trial M3 training RMSE and validation errors
%   experiment_config.mat
%
% Dependencies in the complete original project:
%   compared_method/runComparedMethods.m
%   KR300_joint_handeye_simulation/runJointHandeyeCase.m
%   and the existing M3/PoE model dependencies.
%
% Example:
%   [S,T,out] = testFiveMethodsNoise3Levels();

if nargin < 1 || isempty(seeds)
    seeds = 42:51;
end
if nargin < 2 || isempty(icoaOptions)
    icoaOptions = struct('Mode','point_free_y', ...
        'Population',40,'Iterations',200,'Radius',2);
end
here = fileparts(mfilename('fullpath'));
root = fileparts(here);
if nargin < 3 || isempty(outDir)
    outDir = fullfile(here,'results','noise_sensitivity', ...
        'three_new_noise_levels_10trials');
end
noiseLevels = [0.02,0.01; 0.10,0.03; 0.50,0.05];

validateattributes(seeds,{'numeric'}, ...
    {'vector','real','finite','integer','nonnegative','<=',2^32-1});
seeds = seeds(:)';
assert(numel(seeds)==10 && numel(unique(seeds))==10, ...
    'This study requires 10 DISTINCT seeds (e.g. 42:51).');
assert(isstruct(icoaOptions) && isfield(icoaOptions,'Mode') && ...
    strcmp(string(icoaOptions.Mode),'point_free_y'), ...
    'M3 must use Mode = point_free_y for consistency with previous tests.');

addpath(here,fullfile(root,'KR300_joint_handeye_simulation'), ...
    fullfile(root,'KR300_method_comparison'), ...
    fullfile(root,'KR300_HTM_simulation_full','POE2DH'));
assert(exist('runComparedMethods','file')==2, ...
    'Missing compared_method/runComparedMethods.m');
assert(exist('runJointHandeyeCase','file')==2, ...
    'Missing original runJointHandeyeCase.m: use the complete MATLAB project.');

keys = ["uncalibrated"; "handeye_only"; "handeye_then_kinematics"; ...
        "mdh_point_icoa_free_y"; "poe_joint"];
nMethods = numel(keys);
nCases = size(noiseLevels,1)*numel(seeds);
parts = cell(nCases,1);
caseID = 0;
if ~isfolder(outDir)
    mkdir(outDir);
end
save(fullfile(outDir,'experiment_config.mat'), ...
    'noiseLevels','seeds','icoaOptions');

for n = 1:size(noiseLevels,1)
    for j = 1:numel(seeds)
        cfg = struct();
        cfg.seed = seeds(j);
        cfg.noise = struct( ...
            'enable',true, ...
            'sigmaTrans_mm',noiseLevels(n,1), ...
            'sigmaRot_deg',noiseLevels(n,2));

        % M1 / M2 / M3 / M4 share the same dataset for this seed+noise.
        % The existing project uses its default joint-axis perturbations,
        % just as in runNoiseSensitivity.m (no simulatedMDHOffsets here).
        result = runComparedMethods(cfg,false,icoaOptions);

        % M0: independent uncalibrated reference, not M1's AX=YB estimate.
        % All random configurations/measurements must match M1.
        cfg0 = cfg;
        cfg0.solver.mode = "none";
        cfg0.verbose = false;
        cfg0.checkJacobian = false;
        cfg0.makePlots = false;
        cfg0.saveResults = false;
        cfg0.keepFinalJacobian = false;
        baseline = runJointHandeyeCase(cfg0);
        reference = result.handeye_only;
        assert(isequal(baseline.qCal,reference.qCal) && ...
               isequal(baseline.Bcal_meas,reference.Bcal_meas) && ...
               isequal(baseline.qVal,reference.qVal) && ...
               isequal(baseline.Bval_true,reference.Bval_true), ...
            'M0/M1 dataset mismatch for seed %d, noise condition %d.',cfg.seed,n);

        pos = nan(nMethods,1);
        rot = nan(nMethods,1);
        pos(1) = baseline.post.meanObservedPointErr_mm;
        rot(1) = baseline.post.meanRotErr_deg;
        for m = 2:nMethods
            idx = find(string(result.summary.Method)==keys(m),1,'first');
            assert(~isempty(idx),'Missing comparison method: %s',char(keys(m)));
            pos(m) = result.summary.ValMeanPos_mm(idx);
            rot(m) = result.summary.ValMeanRot_deg(idx);
        end

        % Optional, same diagnostics as the expanded geometry experiment.
        rmseStart = nan(nMethods,1);
        rmseEnd = nan(nMethods,1);
        if isfield(result,'mdh_point_icoa_free_y')
            history = result.mdh_point_icoa_free_y.bestFitness;
            if ~isempty(history)
                rmseStart(4) = sqrt(max(history(1),0));
                rmseEnd(4) = sqrt(max(history(end),0));
            end
        end

        t = table(keys,pos,rot, ...
            repmat(cfg.seed,nMethods,1), ...
            repmat(noiseLevels(n,1),nMethods,1), ...
            repmat(noiseLevels(n,2),nMethods,1), ...
            rmseStart,rmseEnd, ...
            'VariableNames',{'Method','ValMeanPos_mm','ValMeanRot_deg', ...
            'Seed','NoiseTrans_mm','NoiseRot_deg', ...
            'M3InitTrainRMSE_mm','M3FinalTrainRMSE_mm'});
        assert(all(isfinite(t.ValMeanPos_mm)) && ...
               all(isfinite(t.ValMeanRot_deg)), ...
            'Nonfinite validation results at seed %d.',cfg.seed);

        caseID = caseID+1;
        parts{caseID} = t;
        % Checkpoint: protects completed results if a later run fails.
        writetable(vertcat(parts{1:caseID}), ...
            fullfile(outDir,'trials_in_progress.csv'));
        fprintf('[%2d/%2d] Noise %.3g mm / %.3g deg; seed %d completed.\n', ...
            caseID,nCases,noiseLevels(n,1),noiseLevels(n,2),cfg.seed);
    end
end

trials = vertcat(parts{:});
assert(height(trials)==3*10*5,'Unexpected trial-table height.');
summary = groupsummary(trials, ...
    {'NoiseTrans_mm','NoiseRot_deg','Method'}, ...
    {'mean','std'}, {'ValMeanPos_mm','ValMeanRot_deg'});
assert(height(summary)==15 && all(summary.GroupCount==10), ...
    'Incomplete grouped trial statistics.');

writetable(trials,fullfile(outDir,'trials.csv'));
writetable(summary,fullfile(outDir,'summary.csv'));
m3 = trials(trials.Method=="mdh_point_icoa_free_y",:);
writetable(m3,fullfile(outDir,'M3_diagnostics.csv'));
% Note: the training RMSE and validation mean error are different metrics;
% they should not be subtracted or reported as the same quantity.

checkpoint = fullfile(outDir,'trials_in_progress.csv');
if isfile(checkpoint)
    delete(checkpoint);
end
fprintf('\nAll 30 paired calibration trials completed.\n');
fprintf('Method-level results: %d rows; summary: %d rows.\n', ...
    height(trials),height(summary));
fprintf('Results saved to: %s\n',outDir);
end
