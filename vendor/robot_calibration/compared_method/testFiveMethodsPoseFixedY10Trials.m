function [summary,trials,outDir] = testFiveMethodsPoseFixedY10Trials(study,seeds,noiseLevels,dhLevels,icoaOptions,outDir)
% TESTFIVEMETHODSPOSEFIXEDY10TRIALS
% Formal, paired 10-repeat M0--M4 comparison using the *full-pose,
% fixed-Y* MDH-ICOA baseline (M3) instead of the former point/free-Y M3.
%
% Requires the user's ORIGINAL MATLAB project:
%   compared_method/runComparedMethods.m, runPoseICOACase.m
%   KR300_joint_handeye_simulation/runJointHandeyeCase.m
%   KR300_method_comparison/evaluateKR300ComparisonMethodOnDataset.m
%   KR300_HTM_simulation_full/POE2DH/...
%
% Syntax:
% [S,T,path] = testFiveMethodsPoseFixedY10Trials('noise', ...
%       42:51,[.02 .01; .10 .03; .50 .05],[],opts,outDir);
% [S,T,path] = testFiveMethodsPoseFixedY10Trials('geometry', ...
%       42:51,[0 0; .10 .01; .50 .03], ...
%       [0 0; .15 .008; .50 .03; 1 .05],opts,outDir);
%
% For the noise study, default kinematic-axis errors are inherited from
% runJointHandeyeCase/makeDefaultJointHandeyeConfig, like the original
% runNoiseSensitivity. No additional MDH offsets are injected.
% For the geometry study, Gaussian MDH parameter deviations (one draw per
% seed and geometry level) are applied to the true robot, kept constant
% over its 80 calibration and 40 validation configurations.
%
% IMPORTANT: all five methods are scored using the *same* two metrics:
%  (1) mean observed target-origin position error, in mm
%  (2) mean SO(3) rotation-angle error, in degrees.
% Do not substitute runComparedMethods.summary.ValMeanPos_mm for these,
% because its definition changes in the historical point-free-Y mode.
%
% Results include one CSV row per method and calibration trial; summary
% reports mean and sample standard deviation across 10 distinct seeds.
% Supports checkpoint/resume for incomplete experiments in SAME directory.

if nargin < 1 || isempty(study), study = 'noise'; end
study = string(study);
assert(isscalar(study) && any(study == ["noise","geometry"]), ...
    'study must be ''noise'' or ''geometry''.');
if nargin < 2 || isempty(seeds), seeds = 42:51; end
seeds = seeds(:)';
validateattributes(seeds,{'numeric'}, ...
    {'vector','real','finite','integer','nonnegative','<=',2^32-1});
assert(numel(seeds)==10 && numel(unique(seeds))==10, ...
    'Exactly 10 distinct seeds are required (e.g. 42:51).');

if nargin < 3 || isempty(noiseLevels)
    if study == "noise"
        noiseLevels = [0.02 0.01;0.10 0.03;0.50 0.05];
    else
        % Retain the measurement-noise conditions used in the prior
        % geometric-perturbation experiment for a controlled M3 replacement.
        noiseLevels = [0 0;0.10 0.01;0.50 0.03];
    end
end
validateattributes(noiseLevels,{'numeric'}, ...
    {'real','finite','nonnegative','ncols',2});
assert(size(unique(noiseLevels,'rows'),1)==size(noiseLevels,1), ...
    'Duplicate measurement-noise levels.');

if nargin < 4 || isempty(dhLevels)
    if study == "geometry"
        dhLevels = [0 0;0.15 0.008;0.50 0.030;1.00 0.050];
    else
        dhLevels = [NaN NaN]; % No extra MDH offsets in the noise study
    end
end
if study == "geometry"
    validateattributes(dhLevels,{'numeric'}, ...
        {'real','finite','nonnegative','ncols',2});
    assert(size(unique(dhLevels,'rows'),1)==size(dhLevels,1), ...
        'Duplicate geometry levels.');
else
    dhLevels = [NaN NaN];
end

if nargin < 5 || isempty(icoaOptions)
    icoaOptions = struct('Mode','pose_fixed_y', ...
        'Population',40,'Iterations',200,'Radius',2);
end
assert(isstruct(icoaOptions) && isfield(icoaOptions,'Mode') && ...
    string(icoaOptions.Mode)=="pose_fixed_y", ...
    'Formal M3 comparison MUST use Mode = pose_fixed_y.');

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
if nargin < 6 || isempty(outDir)
    outDir = fullfile(here,'results', ...
        char("formal_pose_fixed_y_"+study+"_10trials"));
end
addpath(here,fullfile(root,'KR300_joint_handeye_simulation'), ...
    fullfile(root,'KR300_method_comparison'), ...
    fullfile(root,'KR300_HTM_simulation_full','POE2DH'));
assert(exist('runComparedMethods','file')==2, ...
    'Missing runComparedMethods.m. Put this file in compared_method.');
assert(exist('runJointHandeyeCase','file')==2, ...
    'Missing runJointHandeyeCase.m from complete project.');
assert(exist('evaluateKR300ComparisonMethodOnDataset','file')==2, ...
    'Missing evaluateKR300ComparisonMethodOnDataset.m.');

methodKeys = ["uncalibrated";"handeye_only"; ...
    "handeye_then_kinematics";"mdh_pose_icoa";"poe_joint"];
numExpectedCases = size(noiseLevels,1)*size(dhLevels,1)*numel(seeds);
numExpectedRows = numExpectedCases*numel(methodKeys);
if ~isfolder(outDir), mkdir(outDir); end

% Never silently merge data generated under different test settings.
configPath = fullfile(outDir,'experiment_config.mat');
if isfile(configPath)
    old = load(configPath);
    assert(isfield(old,'study') && isequal(old.study,study) && ...
        isequal(old.seeds,seeds) && ...
        isequaln(old.noiseLevels,noiseLevels) && ...
        isequaln(old.dhLevels,dhLevels) && ...
        isequaln(old.icoaOptions,icoaOptions), ...
        ['Output directory already contains another experimental setup. ', ...
         'Choose a new outDir or restore the matching settings.']);
else
    save(configPath,'study','seeds','noiseLevels','dhLevels','icoaOptions');
end

checkpoint = fullfile(outDir,'trials_in_progress.csv');
finalPath = fullfile(outDir,'trials.csv');
if isfile(checkpoint)
    trials = readtable(checkpoint,'TextType','string');
    fprintf('Resuming from existing checkpoint (%d rows).\n',height(trials));
elseif isfile(finalPath)
    trials = readtable(finalPath,'TextType','string');
    fprintf('Reading existing completed results (%d rows).\n',height(trials));
else
    trials = table();
end
if ~isempty(trials)
    trials.Method = string(trials.Method);
    assert(all(ismember(methodKeys,unique(trials.Method))), ...
        'The output folder contains an unexpected/incomplete method set.');
end

completed = 0;
for d = 1:size(dhLevels,1)
    for n = 1:size(noiseLevels,1)
        for k = 1:numel(seeds)
            sd = seeds(k);
            sigmaP = noiseLevels(n,1);
            sigmaR = noiseLevels(n,2);
            if study == "geometry"
                geomL = dhLevels(d,1);
                geomA = dhLevels(d,2);
            else
                geomL = NaN;
                geomA = NaN;
            end

            % If all 5 method rows already exist, resume at the next case.
            if ~isempty(trials)
                matching = trials.Seed==sd & ...
                    abs(trials.NoiseTrans_mm-sigmaP)<1e-9 & ...
                    abs(trials.NoiseRot_deg-sigmaR)<1e-9;
                if study == "geometry"
                    matching = matching & ...
                        abs(trials.DHLength_mm-geomL)<1e-9 & ...
                        abs(trials.DHAngle_deg-geomA)<1e-9;
                end
                existing = trials(matching,:);
                if height(existing)==5
                    assert(isequal(sort(string(existing.Method)),sort(methodKeys)), ...
                        'Checkpoint has incorrect method keys for seed %d.',sd);
                    completed = completed+1;
                    continue;
                end
                assert(isempty(existing), ...
                    'Partial checkpoint for seed %d. Inspect the CSV before resuming.',sd);
            end

            cfg = struct();
            cfg.seed = sd;
            cfg.noise = struct('enable',any(noiseLevels(n,:)~=0), ...
                'sigmaTrans_mm',sigmaP,'sigmaRot_deg',sigmaR);
            if study == "geometry"
                % Existing project order: [alpha(rad), a(mm),theta(rad), d(mm)].
                sdCols = [deg2rad(geomA),geomL,deg2rad(geomA),geomL];
                rs = RandStream('mrg32k3a','Seed',sd);
                cfg.simulatedMDHOffsets = randn(rs,6,4).*sdCols;
            end

            % M1, M2, M4 + chosen M3 all run on identical calibration data.
            c = runComparedMethods(cfg,false,icoaOptions);
            assert(isfield(c,'mdh_pose_icoa'), ...
                ['M3 was not generated as mdh_pose_icoa. ', ...
                 'Check Mode = pose_fixed_y and runPoseICOACase.m.']);
            ref = c.handeye_only;
            assert(size(ref.qCal,1)==80 && size(ref.qVal,1)==40, ...
                'Expected 80 calibration and 40 validation configurations.');

            % M0: no hand-eye or kinematic correction, same random data.
            cfg0 = cfg;
            cfg0.solver.mode = "none";
            cfg0.verbose = false;
            cfg0.checkJacobian = false;
            cfg0.makePlots = false;
            cfg0.saveResults = false;
            cfg0.keepFinalJacobian = false;
            m0 = runJointHandeyeCase(cfg0);
            assert(isequal(m0.qCal,ref.qCal) && ...
                   isequal(m0.Bcal_meas,ref.Bcal_meas) && ...
                   isequal(m0.qVal,ref.qVal) && ...
                   isequal(m0.Bval_true,ref.Bval_true), ...
                'M0 and calibrated methods do not share the same dataset.');

            % Uniform prediction metric across ALL 5 methods.
            valP = nan(5,1); valR = nan(5,1);
            valP(1) = m0.post.meanObservedPointErr_mm;
            valR(1) = m0.post.meanRotErr_deg;
            modelNames = {"handeye_only","handeye_then_kinematics","poe_joint"};
            modelRows = [2,3,5];
            for a = 1:numel(modelNames)
                r = c.(char(modelNames{a}));
                valP(modelRows(a)) = r.post.meanObservedPointErr_mm;
                valR(modelRows(a)) = r.post.meanRotErr_deg;
            end
            m3 = c.mdh_pose_icoa;
            assert(isequal(m3.Y_est,ref.Y_used), ...
                'M3 Y is not fixed to the shared nominal Y.');
            valP(4) = m3.eval.meanObservedPointErr_mm;
            valR(4) = m3.eval.meanRotErr_deg;

            % Optional M3 diagnostics: training error on measured Bcal;
            % fitness is dimensionless weighted pose cost, NOT an RMSE in mm.
            trainP = nan(5,1); trainR = nan(5,1);
            fitStart = nan(5,1); fitEnd = nan(5,1);
            nearBound = nan(5,1);
            mt = evaluateKR300ComparisonMethodOnDataset( ...
                m3,ref,ref.qCal,ref.Bcal_meas);
            trainP(4) = mt.meanObservedPointErr_mm;
            trainR(4) = mt.meanRotErr_deg;
            if ~isempty(m3.bestFitness)
                fitStart(4) = m3.bestFitness(1);
                fitEnd(4) = m3.bestFitness(end);
            end
            nearBound(4) = nnz(abs(m3.parameters(:)) >= 0.95*icoaOptions.Radius);

            newRows = table(methodKeys,repmat(sd,5,1), ...
                repmat(sigmaP,5,1),repmat(sigmaR,5,1), ...
                repmat(geomL,5,1),repmat(geomA,5,1), ...
                valP,valR,trainP,trainR,fitStart,fitEnd,nearBound, ...
                'VariableNames',{'Method','Seed','NoiseTrans_mm', ...
                'NoiseRot_deg','DHLength_mm','DHAngle_deg', ...
                'ValMeanPos_mm','ValMeanRot_deg', ...
                'M3TrainMeanPos_mm','M3TrainMeanRot_deg', ...
                'M3InitialFitness','M3FinalFitness','M3NearBoundCount'});
            assert(all(isfinite(valP)) && all(isfinite(valR)), ...
                'Nonfinite validation error for seed %d.',sd);
            if isempty(trials)
                trials = newRows;
            else
                trials = [trials;newRows]; %#ok<AGROW>
            end
            completed = completed+1;
            writetable(trials,checkpoint);
            fprintf('[%3d/%3d] %s: seed %d, noise %g/%g, geometry %g/%g done.\n', ...
                completed,numExpectedCases,char(study),sd,sigmaP,sigmaR,geomL,geomA);
        end
    end
end

assert(height(trials)==numExpectedRows, ...
    'Expected %d method rows but found %d.',numExpectedRows,height(trials));
if study == "noise"
    groupVars = {'NoiseTrans_mm','NoiseRot_deg','Method'};
else
    groupVars = {'DHLength_mm','DHAngle_deg', ...
        'NoiseTrans_mm','NoiseRot_deg','Method'};
end
summary = groupsummary(trials,groupVars,{'mean','std'}, ...
    {'ValMeanPos_mm','ValMeanRot_deg'});
assert(all(summary.GroupCount==10) && ...
    height(summary)==numExpectedRows/10, ...
    'Statistical grouping does not contain ten trials per method/condition.');
writetable(trials,finalPath);
writetable(summary,fullfile(outDir,'summary.csv'));
writetable(trials(trials.Method=="mdh_pose_icoa",:), ...
    fullfile(outDir,'M3_diagnostics.csv'));
if isfile(checkpoint), delete(checkpoint); end
fprintf('\nCOMPLETED: %d paired conditions, %d method rows.\n', ...
    numExpectedCases,numExpectedRows);
fprintf('Results: %s\n',outDir);
end
