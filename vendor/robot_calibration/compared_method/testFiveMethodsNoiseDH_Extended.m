function [summary,trials,outDir] = testFiveMethodsNoiseDH_Extended(noiseLevels,dhLevels,seeds,icoaOptions,outDir)
% TESTFIVEMETHODSNOISEDH_EXTENDED
% Five-method paired simulation, including an additional high geometry-error level.
% Requires the ORIGINAL full MATLAB project, including the sibling directories:
%   KR300_joint_handeye_simulation, KR300_method_comparison,
%   KR300_HTM_simulation_full/POE2DH and compared_method.
%
% Example (run from a MATLAB session with the full original project):
%   addpath('compared_method');
%   opts = struct('Mode','point_free_y','Population',40, ...
%                 'Iterations',200,'Radius',2);
%   [S,T,folder] = testFiveMethodsNoiseDH_Extended([],[],42:46,opts);
%
% Default measurement noise SD levels [mm, deg]:
%     [0,0]; [.10,.01]; [.50,.03]
% Default MDH parameter SD levels [mm, deg]:
%     [0,0]; [.15,.008]; [.50,.03]; [1.00,.05]  <-- new high level
%
% Each seed generates its own standard-normal MDH perturbations; only the
% standard deviations are changed across the matched levels. Validation
% is performed on ground-truth noise-free target poses.
%
% IMPORTANT: This function intentionally creates a NEW results directory
% instead of overwriting the supplied original experimental results.

if nargin < 1 || isempty(noiseLevels)
    noiseLevels = [0 0;0.10 0.01;0.50 0.03];
end
if nargin < 2 || isempty(dhLevels)
    dhLevels = [0 0;0.15 0.01;0.50 0.03;1.00 0.05];
end
if nargin < 3 || isempty(seeds)
    seeds = 42:46;
end
if nargin < 4 || isempty(icoaOptions)
    icoaOptions = struct('Mode','point_free_y', ...
        'Population',40,'Iterations',200,'Radius',2);
end
if nargin < 5 || isempty(outDir)
    outDir = fullfile(fileparts(mfilename('fullpath')), ...
        'results','five_methods_noise_dh_extended');
end
assert(strcmp(string(icoaOptions.Mode),'point_free_y'), ...
    'This five-method study expects the point_free_y MDH-ICOA baseline.');

validateattributes(noiseLevels,{'numeric'},{'real','finite','nonnegative','ncols',2});
validateattributes(dhLevels,{'numeric'},{'real','finite','nonnegative','ncols',2});
validateattributes(seeds,{'numeric'},{'real','finite','vector','integer','nonnegative'});
assert(numel(unique(seeds)) == numel(seeds),'Duplicate seeds.');
assert(size(unique(noiseLevels,'rows'),1) == size(noiseLevels,1),'Duplicate noise levels.');
assert(size(unique(dhLevels,'rows'),1) == size(dhLevels,1),'Duplicate DH levels.');

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
addpath(here,fullfile(root,'KR300_joint_handeye_simulation'), ...
    fullfile(root,'KR300_method_comparison'), ...
    fullfile(root,'KR300_HTM_simulation_full','POE2DH'));
assert(exist('runComparedMethods','file')==2,'runComparedMethods.m was not found.');
assert(exist('runJointHandeyeCase','file')==2, ...
    'Original runJointHandeyeCase.m dependency is missing. Use the complete project.');

keys = ["uncalibrated";"handeye_only";"handeye_then_kinematics"; ...
    "mdh_point_icoa_free_y";"poe_joint"];
nMethods = numel(keys);
nCases = numel(seeds)*size(noiseLevels,1)*size(dhLevels,1);
parts = cell(nCases,1);
caseID = 0;

for d = 1:size(dhLevels,1)
    % Code-compatible MDH offset order: [alpha(rad),a(mm),theta(rad),d(mm)].
    offsetsSD = [deg2rad(dhLevels(d,2)),dhLevels(d,1), ...
                 deg2rad(dhLevels(d,2)),dhLevels(d,1)];
    for n = 1:size(noiseLevels,1)
        for k = 1:numel(seeds)
            cfg = struct();
            cfg.seed = seeds(k);
            cfg.noise = struct('enable',any(noiseLevels(n,:)~=0), ...
                'sigmaTrans_mm',noiseLevels(n,1), ...
                'sigmaRot_deg',noiseLevels(n,2));
            rs = RandStream('mrg32k3a','Seed',cfg.seed);
            cfg.simulatedMDHOffsets = randn(rs,6,4).*offsetsSD;

            % M1/M2/M3/M4 share data and the nominal AX=YB initialization.
            c = runComparedMethods(cfg,false,icoaOptions);

            % True M0: no calibration; does not reuse the AX=YB solution.
            cfg0 = cfg;
            cfg0.solver.mode = "none";
            cfg0.verbose = false;
            cfg0.checkJacobian = false;
            cfg0.makePlots = false;
            cfg0.saveResults = false;
            cfg0.keepFinalJacobian = false;
            u = runJointHandeyeCase(cfg0);
            if isfield(u,'qVal') && isfield(c.handeye_only,'qVal')
                assert(isequal(u.qVal,c.handeye_only.qVal), ...
                    'M0 and calibrated methods have different validation configurations.');
            end
            if isfield(u,'Bval_true') && isfield(c.handeye_only,'Bval_true')
                assert(isequal(u.Bval_true,c.handeye_only.Bval_true), ...
                    'M0 and calibrated methods have different ground truth poses.');
            end

            pos = nan(nMethods,1); rot = nan(nMethods,1);
            pos(1) = u.post.meanObservedPointErr_mm;
            rot(1) = u.post.meanRotErr_deg;
            for j = 2:nMethods
                idx = find(string(c.summary.Method)==keys(j),1);
                assert(~isempty(idx),'Missing method: %s',char(keys(j)));
                pos(j) = c.summary.ValMeanPos_mm(idx);
                rot(j) = c.summary.ValMeanRot_deg(idx);
            end

            % Diagnostic for M3: its objective is mean squared target-point
            % error in mm^2 (the square root is a training RMSE in mm).
            initialTrainRMSE = nan(nMethods,1);
            finalTrainRMSE = nan(nMethods,1);
            if isfield(c,'mdh_point_icoa_free_y')
                hist = c.mdh_point_icoa_free_y.bestFitness;
                initialTrainRMSE(4) = sqrt(max(hist(1),0));
                finalTrainRMSE(4) = sqrt(max(hist(end),0));
            end

            t = table(keys,pos,rot, ...
                repmat(cfg.seed,nMethods,1), ...
                repmat(dhLevels(d,1),nMethods,1), ...
                repmat(dhLevels(d,2),nMethods,1), ...
                repmat(noiseLevels(n,1),nMethods,1), ...
                repmat(noiseLevels(n,2),nMethods,1), ...
                initialTrainRMSE,finalTrainRMSE, ...
                'VariableNames',{'Method','ValMeanPos_mm','ValMeanRot_deg', ...
                'Seed','DHLength_mm','DHAngle_deg','NoiseTrans_mm', ...
                'NoiseRot_deg','M3InitTrainRMSE_mm','M3FinalTrainRMSE_mm'});
            caseID = caseID+1;
            parts{caseID} = t;
        end
        fprintf('Completed DH %.3g mm / %.4g deg; noise %.3g mm / %.4g deg (%d paired seeds).\n', ...
            dhLevels(d,:),noiseLevels(n,:),numel(seeds));
    end
end

trials = vertcat(parts{:});
assert(all(isfinite(trials.ValMeanPos_mm)) && all(isfinite(trials.ValMeanRot_deg)), ...
    'Nonfinite validation error encountered.');
summary = groupsummary(trials, ...
    {'DHLength_mm','DHAngle_deg','NoiseTrans_mm','NoiseRot_deg','Method'}, ...
    {'mean','std'},{'ValMeanPos_mm','ValMeanRot_deg'});
assert(height(summary)==nMethods*size(noiseLevels,1)*size(dhLevels,1), ...
    'Incorrect number of experiment conditions.');
if ~isfolder(outDir), mkdir(outDir); end
writetable(trials,fullfile(outDir,'trials.csv'));
writetable(summary,fullfile(outDir,'summary.csv'));

% Also export the M3 generalization-gap diagnostic table.
m3 = trials(trials.Method=="mdh_point_icoa_free_y",:);
m3.TrainToValGap_mm = m3.ValMeanPos_mm-m3.M3FinalTrainRMSE_mm;
writetable(m3,fullfile(outDir,'M3_diagnostics.csv'));

fprintf('Results saved to: %s\n',outDir);
fprintf('To plot: plotCalibrationComparisons(noiseTrialsCsv, fullfile(outDir,''trials.csv''), outDir);\n');
end
