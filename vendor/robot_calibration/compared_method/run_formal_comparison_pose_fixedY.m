% RUN_FORMAL_COMPARISON_POSE_FIXEDY
% Put this script and the two companion .m files in 'compared_method'.
% Run from MATLAB command window: run_formal_comparison_pose_fixedY
%
% To run only one study, set doNoise or doGeometry to false.
% Existing partial results are resumed without repeating completed cases.
clc;
baseDir = fileparts(mfilename('fullpath'));
addpath(baseDir);

seeds = 42:51;
icoa = struct('Mode','pose_fixed_y', ...
    'Population',40,'Iterations',200,'Radius',2);

% Paper B: three NEW measurement-noise conditions, 10 repeats each.
noiseLevels = [
    0.02 0.01;
    0.10 0.03;
    0.50 0.05];

% Paper C: four geometric-error levels; keep previous noise conditions
% so the effect of replacing M3 can be examined independently.
geometryLevels = [0 0;
    0.15 0.01;
    0.50 0.03;
    1.00 0.05];
geometryNoiseLevels = [
    0 0;
    0.10 0.01;
    0.50 0.03];

% -------- RUN OPTIONS ---------------------------------------------
doNoise = true;
doGeometry = true;
makeFigures = true;
% ------------------------------------------------------------------

% noiseDir = fullfile(baseDir,'results', ...
%     'formal_pose_fixed_y_noise_10trials');
% geomDir = fullfile(baseDir,'results', ...
%     'formal_pose_fixed_y_geometry_10trials');


% 新测量噪声实验
noiseDir = fullfile(baseDir, 'results', ...
    'formal_pose_fixed_y_noise_new_10trials');

% 新几何扰动实验
geomDir = fullfile(baseDir, 'results', ...
    'formal_pose_fixed_y_geometry_new_10trials');

% 新论文图形输出目录
figDir = fullfile(baseDir, 'results', ...
    'formal_pose_fixed_y_figures_new');


if doNoise
    [Snoise,Tnoise,noiseDir] = testFiveMethodsPoseFixedY10Trials( ...
        'noise',seeds,noiseLevels,[],icoa,noiseDir);
end
if doGeometry
    [Sgeom,Tgeom,geomDir] = testFiveMethodsPoseFixedY10Trials( ...
        'geometry',seeds,geometryNoiseLevels,geometryLevels,icoa,geomDir);
end

% if makeFigures
%     noiseCsv = fullfile(noiseDir,'trials.csv');
%     geomCsv = fullfile(geomDir,'trials.csv');
%     if isfile(noiseCsv) && isfile(geomCsv)
%         plotCalibrationBoxStyle_PoseFixedY( ...
%             noiseCsv,geomCsv,fullfile(baseDir,'results', ...
%             'formal_pose_fixed_y_paper_figures'));
%     else
%         fprintf('Plots skipped: run both studies or supply existing CSVs.\n');
%     end
% end

if makeFigures
    noiseCsv = fullfile(noiseDir, 'trials.csv');
    geomCsv = fullfile(geomDir, 'trials.csv');

    if isfile(noiseCsv) && isfile(geomCsv)
        plotCalibrationBoxStyle_PoseFixedY( ...
            noiseCsv, geomCsv, figDir);
    else
        fprintf('Plots skipped: missing CSV files.\n');
    end
end

fprintf('Formal MDH-ICOA pose/fixed-Y comparison finished.\n');
