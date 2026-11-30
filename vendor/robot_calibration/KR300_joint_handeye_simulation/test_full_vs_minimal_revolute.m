%% Controlled comparison: 42D unconstrained twist vs 30D minimal revolute axis
% Both runs use the same seed, therefore the same true robot, calibration
% poses, validation poses, measurement noise and initial X.
clear; clc; close all;

thisDir = fileparts(mfilename('fullpath'));
addpath(thisDir);

seed = 42;
base = makeDefaultJointHandeyeConfig();
base.numCalibrationSamples = 40;
base.numValidationSamples = 120;
base.checkJacobian = true;
base.verbose = false;
base.makePlots = false;
base.saveResults = false;

% Change this block for the desired noise condition.
base.noise.enable = true;
base.noise.sigmaTrans_mm = 0.1;
base.noise.sigmaRot_deg = 0.05;

cfgFull = base;
cfgFull.solver.mode = "joint";
fullResult = runJointHandeyeCase(cfgFull,seed);

cfgMin = base;
cfgMin.solver.mode = "joint_minimal_revolute";
minResult = runJointHandeyeCase(cfgMin,seed);

Method = ["Full 6D twist"; "Minimal revolute 4D"];
Dim = [fullResult.history.numParameters; minResult.history.numParameters];
Rank = [fullResult.history.finalRank; minResult.history.finalRank];
MeanPos_mm = [fullResult.post.meanPosErr_mm; minResult.post.meanPosErr_mm];
MeanRot_deg = [fullResult.post.meanRotErr_deg; minResult.post.meanRotErr_deg];
XTrans_mm = [fullResult.post.XTransErr_mm; minResult.post.XTransErr_mm];
XRot_deg = [fullResult.post.XRotErr_deg; minResult.post.XRotErr_deg];
MeanAxisPoint_mm = [fullResult.post.meanAxisPointErr_mm; minResult.post.meanAxisPointErr_mm];
MeanAxisDir_deg = [fullResult.post.meanAxisDirErr_deg; minResult.post.meanAxisDirErr_deg];
CondNorm = [fullResult.history.finalObservabilityColumnNormalized.condition; ...
            minResult.history.finalObservabilityColumnNormalized.condition];
MinSigmaNorm = [fullResult.history.finalObservabilityColumnNormalized.minSingular; ...
                minResult.history.finalObservabilityColumnNormalized.minSingular];
MaxWNormErr = [fullResult.post.maxAbsWNormMinusOne; minResult.post.maxAbsWNormMinusOne];
MaxWDotV = [fullResult.post.maxAbsWDotV; minResult.post.maxAbsWDotV];

T = table(Method,Dim,Rank,MeanPos_mm,MeanRot_deg,XTrans_mm,XRot_deg, ...
    MeanAxisPoint_mm,MeanAxisDir_deg,CondNorm,MinSigmaNorm,MaxWNormErr,MaxWDotV);

disp(T);

fprintf('\nSame-data comparison complete.\n');
fprintf('Minimal Jacobian check: rel %.3e, max-col %.3e\n', ...
    minResult.jacobianCheck.relErr, minResult.jacobianCheck.maxColErr);

results.full = fullResult;
results.minimal = minResult;
results.table = T;
