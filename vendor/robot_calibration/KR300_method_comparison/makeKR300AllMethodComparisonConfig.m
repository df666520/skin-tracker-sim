function cfg = makeKR300AllMethodComparisonConfig()
%MAKEKR300ALLMETHODCOMPARISONCONFIG Defaults for unified method comparison.

thisDir = fileparts(mfilename('fullpath'));
projectRoot = fileparts(thisDir);

cfg.projectRoot = projectRoot;
cfg.jointDir = fullfile(projectRoot, 'KR300_joint_handeye_simulation');
cfg.panDir = fullfile(projectRoot, 'Pan_LMI_comparison');
cfg.htmDir = fullfile(projectRoot, 'KR300_HTM_simulation_full');
cfg.htmPoe2DhDir = fullfile(cfg.htmDir, 'POE2DH');
cfg.outputDir = fullfile(thisDir, 'results');
cfg.seed = 42;
cfg.verbose = true;

cfg.methodList = ["nominal", "pan_lmi_sdp", "htm_full", "proposed_joint_lm"];
cfg.saveResults = true;
cfg.resultFile = fullfile(cfg.outputDir, 'kr300_all_method_comparison_result.mat');
cfg.tableFile = fullfile(cfg.outputDir, 'kr300_all_method_comparison_table.csv');

cfg.makePlots = true;
cfg.plot.visible = "off";
cfg.plot.outputDir = fullfile(cfg.outputDir, 'figures');
cfg.plot.saveFigures = true;
cfg.plot.saveMatlabFigures = false;
cfg.plot.closeAfterSave = true;

cfg.proposed.verbose = true;

repoRootEnv = getenv('PAN_LMI_REPO_ROOT');
if isempty(repoRootEnv)
    repoRootEnv = 'D:\PHD\第五篇论文\Code\RobCalib_AXYB-main\RobCalib_AXYB-main';
end

pythonExeEnv = getenv('PAN_LMI_PYTHON_EXE');
if isempty(pythonExeEnv)
    pythonExeEnv = 'D:\anaconda3\envs\lmiSDP\python.exe';
end

cfg.pan.enable = true;
cfg.pan.repoRoot = repoRootEnv;
cfg.pan.pythonExe = pythonExeEnv;

cfg.htm.enable = true;
cfg.htm.verbose = true;
cfg.htm.checkJacobian = false;
cfg.htm.jacobianCheckColumns = 36;
cfg.htm.checkFKConversion = true;
cfg.htm.numFKCheckSamples = 10;
cfg.htm.fkConversionTolerance = 1e-7;
cfg.htm.identifiabilityMode = 'keep_x_all'; % QR selection disabled; 30 HTM + 6 X, fixed Y
cfg.htm.rankToleranceFactor = 1.0;
cfg.htm.rotationProjection = 'svd';
cfg.htm.printActiveParameters = true;
cfg.htm.keepFinalJacobian = false;

cfg.htm.initialYTranslation_mm = [0; 0; 0];
cfg.htm.initialYRotation_deg = [0; 0; 0];
end
