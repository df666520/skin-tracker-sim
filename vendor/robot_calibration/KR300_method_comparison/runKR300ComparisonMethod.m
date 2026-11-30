function methodResult = runKR300ComparisonMethod( ...
    methodName, problem, comparisonCfg, proposedResult)
%RUNKR300COMPARISONMETHOD Dispatch one comparison method.
%
% Add future methods by implementing runXXXComparisonCase(problem,cfg) and
% registering a new case branch below.

methodName = string(methodName);

switch methodName
    case "nominal"
        methodResult.method = "nominal";
        methodResult.label = "Nominal";
        methodResult.eval = problem.nominalEval;
        methodResult.info = struct('iterations',0);
        methodResult.success = isfinite(problem.nominalEval.meanPosErr_mm);
        methodResult.runtime_sec = 0;

    case "proposed_joint_lm"
        methodResult = runProposedJointLieLMComparisonCase(proposedResult);

    case "pan_lmi_sdp"
        if ~comparisonCfg.pan.enable
            error('Method pan_lmi_sdp was requested, but comparisonCfg.pan.enable is false.');
        end
        methodResult = runPanLMISDPComparisonCase(problem, comparisonCfg.pan);

    case "htm_full"
        if ~comparisonCfg.htm.enable
            error('Method htm_full was requested, but comparisonCfg.htm.enable is false.');
        end
        methodResult = runHTMFullComparisonCase(problem, comparisonCfg.htm);

    case "htm_full_all"
        if ~comparisonCfg.htm.enable
            error('Method htm_full_all was requested, but comparisonCfg.htm.enable is false.');
        end
        htmAllCfg = comparisonCfg.htm;
        htmAllCfg.identifiabilityMode = 'all';
        methodResult = runHTMFullComparisonCase(problem, htmAllCfg);
        methodResult.method = "htm_full_all";
        methodResult.label = "HTM full all";

    otherwise
        error(['Unknown comparison method: %s. ', ...
               'Add a case branch in runKR300ComparisonMethod.m.'], methodName);
end
end
