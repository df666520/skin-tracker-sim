function comparison = main_KR300_all_method_comparison()
%MAIN_KR300_ALL_METHOD_COMPARISON Unified entry for all KR300 methods.

thisDir = fileparts(mfilename('fullpath'));
projectRoot = fileparts(thisDir);
jointDir = fullfile(projectRoot, 'KR300_joint_handeye_simulation');

addpath(thisDir);
addpath(jointDir);

jointCfg = makeDefaultJointHandeyeConfig();
jointCfg.verbose = true;
jointCfg.makePlots = false;
jointCfg.saveResults = false;
jointCfg.keepFinalJacobian = true;
jointCfg.checkJacobian = false;
jointCfg.solver.mode = "joint";

comparisonCfg = makeKR300AllMethodComparisonConfig();
comparisonCfg.methodList = [ ...
    "nominal", ...
    "pan_lmi_sdp", ...
    "htm_full", ...
    "proposed_joint_lm"];
comparisonCfg.saveResults = true;
comparisonCfg.makePlots = true;

comparison = runKR300AllMethodComparison( ...
    jointCfg, comparisonCfg, jointCfg.seed);
end
