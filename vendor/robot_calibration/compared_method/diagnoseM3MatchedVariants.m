function [trials, summary, outDir] = diagnoseM3MatchedVariants(seeds, noiseLevels, outDir, includeLargerBudget)
% DIAGNOSEM3MATCHEDVARIANTS Compare M3 formulations on matched KR300 data.
%
% Tests:
%   M3_point_freeY_40x200: current point-only, free-Y baseline (33 variables)
%   M3_pose_fixedY_40x200: full-pose, fixed-Y baseline (30 variables)
%   M3_pose_fixedY_80x500: higher ICOA budget (optional, 30 variables)
%   M4_LiePoE: proposed method on exactly the same calibration/validation data
%
% All position scores are the SAME metric: meanObservedPointErr_mm.
% Orientation uses meanRotErr_deg. Per-trial training errors for M3 are
% evaluated on its actual measured calibration poses, not its internal cost.
% No external Statistics Toolbox functions are needed for the diagnostics.
%
% Usage (first run only 3 seeds):
%  [t,s,d] = diagnoseM3MatchedVariants(42:44,[],[],false);
% Full paired evaluation:
%  [t,s,d] = diagnoseM3MatchedVariants(42:51,[],[],true);
%
% Dependencies: original full project with compared_method,
% KR300_joint_handeye_simulation, KR300_method_comparison, and POE2DH.
%
% IMPORTANT: this is a diagnostic comparison; it does not silently replace
% the M3 method defined in previously reported manuscript results.

if nargin < 1 || isempty(seeds), seeds = 42:44; end
if nargin < 2 || isempty(noiseLevels)
    noiseLevels = [0.02 0.01; 0.10 0.03; 0.50 0.05];
end
if nargin < 3 || isempty(outDir)
    outDir = fullfile(fileparts(mfilename('fullpath')), 'results', 'm3_matched_diagnostic');
end
if nargin < 4 || isempty(includeLargerBudget), includeLargerBudget = false; end

seeds = seeds(:)';
validateattributes(seeds,{'numeric'},{'real','finite','vector','integer','nonnegative'});
assert(numel(unique(seeds)) == numel(seeds), 'Duplicate seeds.');
validateattributes(noiseLevels,{'numeric'},{'real','finite','nonnegative','ncols',2});

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
addpath(here,fullfile(root,'KR300_joint_handeye_simulation'), ...
    fullfile(root,'KR300_method_comparison'), ...
    fullfile(root,'KR300_HTM_simulation_full','POE2DH'));
assert(exist('runComparedMethods','file')==2, 'Missing runComparedMethods.m');
assert(exist('runPoseICOACase','file')==2, 'Missing runPoseICOACase.m');
assert(exist('evaluateKR300ComparisonMethodOnDataset','file')==2, ...
    'Missing evaluateKR300ComparisonMethodOnDataset.m');
if ~isfolder(outDir), mkdir(outDir); end
save(fullfile(outDir,'experiment_config.mat'), ...
    'seeds','noiseLevels','includeLargerBudget');

pointOpt = struct('Mode','point_free_y', ...
    'Population',40,'Iterations',200,'Radius',2);
poseOpt = struct('Mode','pose_fixed_y', ...
    'Population',40,'Iterations',200,'Radius',2);
largeOpt = struct('Mode','pose_fixed_y', ...
    'Population',80,'Iterations',500,'Radius',2);

rows = cell(numel(seeds)*size(noiseLevels,1),1);
caseID=0;
for n=1:size(noiseLevels,1)
    for j=1:numel(seeds)
        cfg = struct();
        cfg.seed = seeds(j);
        cfg.noise = struct('enable',true, ...
           'sigmaTrans_mm',noiseLevels(n,1), ...
           'sigmaRot_deg',noiseLevels(n,2));

        % One common trial (and M4 solution); M3 point variant is included.
        comparison = runComparedMethods(cfg,false,pointOpt);
        reference = comparison.handeye_only;
        fPoint = comparison.mdh_point_icoa_free_y;

        % Same data and optimization budget, but use full 6D pose / fixed Y.
        fPose = runPoseICOACase(reference, ...
            'Mode','pose_fixed_y', ...
            'Population',poseOpt.Population, ...
            'Iterations',poseOpt.Iterations, ...
            'Radius',poseOpt.Radius);

        fits = {fPoint,fPose};
        names = ["M3_point_freeY_40x200";"M3_pose_fixedY_40x200"];
        opts = {pointOpt,poseOpt};
        if includeLargerBudget
            fLarge = runPoseICOACase(reference, ...
                'Mode','pose_fixed_y', ...
                'Population',largeOpt.Population, ...
                'Iterations',largeOpt.Iterations, ...
                'Radius',largeOpt.Radius);
            fits{end+1} = fLarge;
            opts{end+1} = largeOpt;
            names(end+1,1) = "M3_pose_fixedY_80x500";
        end

        m = numel(fits);
        seedCol = repmat(cfg.seed,m+1,1);
        sigmaPCol = repmat(noiseLevels(n,1),m+1,1);
        sigmaRCol = repmat(noiseLevels(n,2),m+1,1);
        methodCol = [names;"M4_LiePoE"];
        valPos = nan(m+1,1); valOri = nan(m+1,1);
        trainPos = nan(m+1,1); trainOri = nan(m+1,1);
        boundCount = nan(m+1,1);
        initialFit = nan(m+1,1); finalFit = nan(m+1,1);
        for k=1:m
            f = fits{k};
            % SAME evaluation fields for both M3 variants (NOT runComparedMethods
            % mixed summary, which changes the position metric by Mode).
            valPos(k) = f.eval.meanObservedPointErr_mm;
            valOri(k) = f.eval.meanRotErr_deg;
            train = evaluateKR300ComparisonMethodOnDataset( ...
                f,reference,reference.qCal,reference.Bcal_meas);
            trainPos(k) = train.meanObservedPointErr_mm;
            trainOri(k) = train.meanRotErr_deg;
            boundCount(k) = nnz(abs(f.parameters(:)) >= 0.95*opts{k}.Radius);
            initialFit(k) = f.bestFitness(1);
            finalFit(k) = f.bestFitness(end);
        end
        valPos(end) = comparison.poe_joint.post.meanObservedPointErr_mm;
        valOri(end) = comparison.poe_joint.post.meanRotErr_deg;

        % Do not compare raw fitness values across the two modes: their
        % objectives have different physical units and normalizations.
        rows{caseID+1} = table(methodCol,seedCol,sigmaPCol,sigmaRCol, ...
            trainPos,trainOri,valPos,valOri,boundCount,initialFit,finalFit, ...
            'VariableNames',{'Method','Seed','NoiseTrans_mm','NoiseRot_deg', ...
            'TrainMeanPos_mm','TrainMeanOri_deg', ...
            'ValMeanPos_mm','ValMeanRot_deg', ...
            'NearBoundCount','InitialFitness','FinalFitness'});
        caseID = caseID+1;
        partial = vertcat(rows{1:caseID});
        writetable(partial,fullfile(outDir,'trials_in_progress.csv'));
        fprintf('M3 diagnostic %d/%d: seed %d, noise %g mm / %g deg.\n', ...
            caseID,numel(rows),cfg.seed,noiseLevels(n,:));
    end
end

trials = vertcat(rows{:});
summary = groupsummary(trials,{'NoiseTrans_mm','NoiseRot_deg','Method'}, ...
    {'mean','std'},{'TrainMeanPos_mm','TrainMeanOri_deg', ...
    'ValMeanPos_mm','ValMeanRot_deg','NearBoundCount'});
writetable(trials,fullfile(outDir,'trials.csv'));
writetable(summary,fullfile(outDir,'summary.csv'));
if isfile(fullfile(outDir,'trials_in_progress.csv'))
    delete(fullfile(outDir,'trials_in_progress.csv'));
end
fprintf('Finished. Results: %s\n',outDir);
end
