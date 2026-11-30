% RUN_DIAGNOSE_M3: place together with diagnoseM3MatchedVariants.m
% in your project's compared_method folder. Run from MATLAB Editor.
clc;
baseDir = fileparts(mfilename('fullpath'));
addpath(baseDir);

% First use 3 seeds to check the behavior quickly.
% Change seeds to 42:51 after confirming the results.
seeds = 42:44;
noiseLevels = [0.02 0.01;0.10 0.03;0.50 0.05];
outDir = fullfile(baseDir,'results','m3_matched_diagnostic');

% false: two 40x200 M3 modes plus M4. Set true to add 80x500 M3.
includeLargerBudget = false;
[T,S,outDir] = diagnoseM3MatchedVariants( ...
    seeds,noiseLevels,outDir,includeLargerBudget);

fprintf('Saved: %s\n',fullfile(outDir,'summary.csv'));
disp(S(:,{'NoiseTrans_mm','NoiseRot_deg','Method', ...
    'mean_ValMeanPos_mm','mean_ValMeanRot_deg'}));
