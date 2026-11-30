%% KR300 joint-kinematic + hand-eye calibration baseline
% This wrapper keeps the original one-command workflow while the reusable
% implementation lives in runJointHandeyeCase.m.

clear; clc; close all;

cfg = makeDefaultJointHandeyeConfig();
cfg.verbose = true;
cfg.makePlots = true;
cfg.saveResults = true;
cfg.saveResultPath = 'joint_handeye_sim_result.mat';

result = runJointHandeyeCase(cfg, cfg.seed);
disp(result.summary);
