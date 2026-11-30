function result = runPanLMISDPComparisonCase(problem, panCfg)
%RUNPANLMISDPCOMPARISONCASE Pan LMI-SDP coordinate-calibration baseline.

tTotal = tic;
[X_est, Y_est, info] = solvePanLMISDPBaseline( ...
    problem.qCal, problem.Bcal_meas, problem.xi_nom, ...
    problem.M_fixed, panCfg);

evalOut = evaluatePanLMIBaseline( ...
    problem.qVal, problem.Bval_true, problem.xi_nom, problem.M_fixed, ...
    X_est, Y_est, problem.X_true, problem.Y_true);

info.iterations = NaN;
info.finalCost = NaN;
info.finalRank = NaN;
info.activeDim = NaN;
info.finalCondition = NaN;

result.method = "pan_lmi_sdp";
result.label = "Pan LMI-SDP";
result.X_est = X_est;
result.Y_est = Y_est;
result.eval = evalOut;
result.info = info;
result.success = isfinite(evalOut.meanPosErr_mm) && info.status == 0;
result.runtime_sec = toc(tTotal);
end
