%% Smoke test: 30D minimal revolute-axis + hand-eye calibration
clear; clc; close all;

thisDir = fileparts(mfilename('fullpath'));
addpath(thisDir);

cfg = makeDefaultJointHandeyeConfig();
cfg.solver.mode = "joint_minimal_revolute";
cfg.numCalibrationSamples = 40;
cfg.numValidationSamples = 120;
cfg.noise.enable = true;
cfg.checkJacobian = true;
cfg.verbose = true;
cfg.makePlots = false;
cfg.saveResults = false;

seed = 42;
result = runJointHandeyeCase(cfg,seed);

fprintf('\n===== Minimal revolute smoke-test summary =====\n');
fprintf('Expected parameter dimension : 30 (= 6x4 + 6)\n');
fprintf('Jacobian relative error      : %.3e\n', result.jacobianCheck.relErr);
fprintf('Jacobian max column error    : %.3e\n', result.jacobianCheck.maxColErr);
fprintf('Final rank / dimension       : %d / %d\n', ...
    result.history.finalRank, result.history.numParameters);
fprintf('Mean position error          : %.9e mm\n', result.post.meanPosErr_mm);
fprintf('Mean rotation error          : %.9e deg\n', result.post.meanRotErr_deg);
fprintf('X translation error          : %.9e mm\n', result.post.XTransErr_mm);
fprintf('X rotation error             : %.9e deg\n', result.post.XRotErr_deg);
fprintf('max ||w||-1                  : %.3e\n', result.post.maxAbsWNormMinusOne);
fprintf('max |w^T v|                  : %.3e\n', result.post.maxAbsWDotV);
