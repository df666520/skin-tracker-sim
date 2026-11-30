clc;
clear;

% Place this script and the two new functions in compared_method/.
baseDir = fileparts(mfilename('fullpath'));
addpath(baseDir);

% M3 settings: unchanged from the earlier experiment.
opts = struct('Mode','point_free_y', ...
    'Population',40,'Iterations',200,'Radius',2);
seeds = 42:51;   % 10 independent paired trials
outDir = fullfile(baseDir,'results','noise_sensitivity', ...
    'three_new_noise_levels_10trials');

% Three noise levels are fixed inside the test function:
%   Low:    0.02 mm / 0.01 deg
%   Medium: 0.10 mm / 0.03 deg
%   High:   0.50 mm / 0.05 deg
[S,T,outDir] = testFiveMethodsNoise3Levels(seeds,opts,outDir);

% Grouped boxplots: linear Y axis; no outlier markers; FIG/PNG/SVG.
plotNoise3LevelsBoxplots(fullfile(outDir,'trials.csv'), ...
    fullfile(outDir,'paper_boxplots'));

fprintf('\nNew noise experiment and plots completed.\n%s\n',outDir);
