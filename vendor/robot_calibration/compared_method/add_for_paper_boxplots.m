clc;
clear;

% Main script is saved inside compared_method.
baseDir = fileparts(mfilename('fullpath'));
addpath(baseDir);

% Read existing trial data; NO recalibration or M3 diagnosis is triggered.
noiseCsv = fullfile(baseDir, 'results', 'noise_sensitivity', ...
    'with_point_icoa_free_y', 'trials.csv');
geoCsv = fullfile(baseDir, 'results', ...
    'five_methods_noise_dh_extended', 'trials.csv');
outDir = fullfile(baseDir, 'results', 'paper_boxplots');

assert(isfile(noiseCsv), 'Missing noise CSV: %s', noiseCsv);
assert(isfile(geoCsv), 'Missing geometry CSV: %s', geoCsv);

plotCalibrationBoxStyle(noiseCsv, geoCsv, outDir);
fprintf('Finished. Output folder:\n%s\n', outDir);
