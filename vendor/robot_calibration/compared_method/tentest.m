
clc;
clear;

% 当前脚本所在目录
baseDir = fileparts(mfilename('fullpath'));
addpath(baseDir);

%% 1. 几何扰动实验：10次独立重复

opts = struct( ...
    'Mode', 'point_free_y', ...
    'Population', 40, ...
    'Iterations', 200, ...
    'Radius', 2);

% 10个随机种子
seeds = 42:51;

% 单独建立新的结果目录
outDir = fullfile(baseDir, 'results', ...
    'five_methods_noise_dh_10trials');

% 执行实验
[S, T, outDir] = testFiveMethodsNoiseDH_Extended( ...
    [], [], seeds, opts, outDir);

%% 2. 绘制分组箱线图

% 原有测量噪声实验数据
noiseCsv = fullfile(baseDir, 'results', ...
    'noise_sensitivity', ...
    'with_point_icoa_free_y', 'trials.csv');

% 新的10次重复几何扰动数据
geoCsv = fullfile(outDir, 'trials.csv');

% 图形输出目录
figDir = fullfile(outDir, 'paper_boxplots');

assert(isfile(noiseCsv), '未找到测量噪声实验数据');
assert(isfile(geoCsv), '未找到几何扰动实验数据');

% plotCalibrationBoxStyle(noiseCsv, geoCsv, figDir);
plotCalibrationBoxStyle_NoOutliers( ...
    noiseCsv, geoCsv, figDir);

fprintf('\n全部实验和绘图已完成。\n');
