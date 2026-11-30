function result = runProposedJointLieLMComparisonCase(proposedResult)
%RUNPROPOSEDJOINTLIELMCOMPARISONCASE Wrap the already-run proposed method.
%
% The external method identifier remains "proposed_joint_lm" so that the
% existing experiment aggregation and plotting scripts remain compatible.
% The label records whether the 42D full-twist or 30D minimal-revolute
% parameterization was actually used.

result.method = "proposed_joint_lm";
result.label = "Proposed";
if isfield(proposedResult, 'cfg') && isfield(proposedResult.cfg, 'solver') && ...
        isfield(proposedResult.cfg.solver, 'mode') && ...
        string(proposedResult.cfg.solver.mode) == "joint_minimal_revolute"
    result.label = "Proposed-Minimal";
end

result.eval = proposedResult.post;
result.info = proposedResult.history;
result.info.iterations = numel(proposedResult.history.cost);
result.info.finalRank = proposedResult.history.finalRank;
result.info.activeDim = proposedResult.history.numActiveParameters;
result.info.finalCondition = proposedResult.history.finalCondition;
result.success = isfinite(proposedResult.post.meanPosErr_mm);
result.qualityPass = proposedResult.success;
result.runtime_sec = proposedResult.comparisonRuntime_sec;
result.xi_est = proposedResult.xi_est;
result.X_est = proposedResult.X_est;
result.Y_est = proposedResult.Y_est;
end
