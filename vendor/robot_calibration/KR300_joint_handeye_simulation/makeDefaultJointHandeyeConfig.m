function cfg = makeDefaultJointHandeyeConfig()
%MAKEDEFAULTJOINTHANDEYECONFIG Default settings for KR300 joint hand-eye tests.

cfg.seed = 42;
cfg.numCalibrationSamples = 80;
cfg.numValidationSamples  = 40;

cfg.maxIterations         = 50;
cfg.stepTolerance         = 1e-10;
cfg.costTolerance         = 1e-12;
cfg.initialLambda         = 1e-3;
cfg.maxLMTrials           = 12;
cfg.characteristicLength  = 1000.0; % mm; balances translation and rotation

cfg.checkJacobian         = true;
cfg.jacobianCheckColumns  = 42;

cfg.verbose               = true;
cfg.makePlots             = false;
cfg.saveResults           = false;
cfg.saveResultPath        = 'joint_handeye_case_result.mat';
cfg.keepFinalJacobian     = true;

% Solver modes:
%   "joint"                         optimize unconstrained 6D xi and X together
%   "joint_minimal_revolute"        optimize 4D physical revolute axes and X together
%   "joint_y"                       optimize xi, X, and Y together
%   "joint_y_prior"                 optimize xi, X, and Y with a Y prior
%   "kinematic_only"                optimize xi with X fixed
%   "handeye_only"                  optimize X with xi fixed
%   "sequential_kinematic_handeye"  optimize xi, then X
%   "sequential_handeye_kinematic"  optimize X, then xi
%   "none"                          no optimization, evaluate initial model
cfg.solver.mode           = "joint";

% Minimal revolute-axis mode uses 4 local DOFs per joint (two transverse
% axis translations + two axis-direction rotations) and 6 DOFs for X.
% No encoder-zero-offset parameter is included in this diagnostic model.
cfg.minimalRevolute.axisDofPerJoint = 4;

% Simulated geometric errors of the robot joint axes.
cfg.axisPointStd_mm       = 1.5/10;
cfg.axisDirectionStd_deg  = 0.08/10;

% xi0 = xi_true + initialKinematicScale * (xi_nom - xi_true).
% The default value 1 reproduces the original script, where xi0 = xi_nom.
cfg.initialKinematicScale = 1.0;

% Initial hand-eye error relative to the true X.
cfg.initialXTranslation_mm = [8; -6; 5]/10;
cfg.initialXRotation_deg   = [0.40; -0.30; 0.50]/10;

cfg.noise.enable          = false;
cfg.noise.sigmaTrans_mm   = 0.02;
cfg.noise.sigmaRot_deg    = 0.002;


cfg.yError.enable         = false;
cfg.yError.translation_mm = [0.10; -0.10; 0.10];
cfg.yError.rotation_deg   = [0.005; -0.005; 0.005];

% Optional Y estimation prior. The prior is centered at the initial Y used
% by the solver, so it should be interpreted as independent knowledge of Y.
cfg.yEstimation.prior.sigmaTrans_mm = 2.0;
cfg.yEstimation.prior.sigmaRot_deg = 0.10;

cfg.sampleRangeDeg = [ ...
    -90,   90; ...  % A1
    -120, -60; ...  % A2
      0,  140; ...  % A3
    -180, 180; ...  % A4
     -95,  95; ...  % A5
     -90,  90];     % A6

% Optional pose overrides, used by experiment-design scripts.
cfg.poseOverride.calibration.enable = false;
cfg.poseOverride.calibration.q = [];
cfg.poseOverride.calibration.qControllerDeg = [];
cfg.poseOverride.validation.enable = false;
cfg.poseOverride.validation.q = [];
cfg.poseOverride.validation.qControllerDeg = [];

cfg.success.maxMeanPosErr_mm = 1e-6;
cfg.success.maxMeanRotErr_deg = 1e-6;
cfg.success.maxXTransErr_mm = 1e-6;
cfg.success.maxXRotErr_deg = 1e-6;
cfg.success.requireFullRank = true;
end
