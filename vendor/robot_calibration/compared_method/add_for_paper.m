
clc;
clear;

% 获取当前脚本所在目录，避免相对路径错误
baseDir = fileparts(mfilename('fullpath'));
addpath(baseDir);

%% 1. 扩展几何扰动实验
opts = struct( ...
    'Mode', 'point_free_y', ...
    'Population', 40, ...
    'Iterations', 200, ...
    'Radius', 2);

% 已成功运行过，可以先注释，避免重复计算
% [S,T,outDir] = testFiveMethodsNoiseDH_Extended( ...
%     [], [], 42:46, opts);

% 直接读取已经完成的扩展实验
outDir = fullfile(baseDir, 'results', ...
    'five_methods_noise_dh_extended');

geoCsv = fullfile(outDir, 'trials.csv');

assert(isfile(geoCsv), ...
    '未找到几何扰动实验数据: %s', geoCsv);

%% 2. 绘制实验对比图

% 原始测量噪声实验 CSV
noiseCsv = fullfile(baseDir, 'results', ...
    'noise_sensitivity', ...
    'with_point_icoa_free_y', 'trials.csv');

% 检查文件是否存在
if isfile(noiseCsv)

    fprintf('找到测量噪声数据: %s\n', noiseCsv);

    plotCalibrationComparisons( ...
        noiseCsv, ...
        geoCsv, ...
        fullfile(outDir, 'paper_figures'));

else
    fprintf('\n未找到原始测量噪声数据。\n');
    fprintf('预期路径:\n%s\n\n', noiseCsv);

    % 搜索 results 下所有 trials.csv
    files = dir(fullfile(baseDir, ...
        'results', '**', 'trials.csv'));

    fprintf('当前找到的 CSV 文件:\n');
    for k = 1:numel(files)
        fprintf('%s\n', ...
            fullfile(files(k).folder, files(k).name));
    end
end

%% 3. 诊断 M3 高噪声表现

% 建议先使用少量种子检查运行情况
diagnoseM3HighNoise(42:46, [40 200; 80 500]);
