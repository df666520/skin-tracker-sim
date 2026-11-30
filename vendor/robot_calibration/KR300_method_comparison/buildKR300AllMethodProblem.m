function problem = buildKR300AllMethodProblem(jointResult)
%BUILDKR300ALLMETHODPROBLEM Extract one common dataset for all baselines.

problem.seed = jointResult.seed;
problem.cfg = jointResult.cfg;
problem.model = jointResult.model;

problem.xi_nom = jointResult.model.xi_nom;
problem.xi_true = jointResult.xi_true;
problem.M_fixed = jointResult.M_fixed;
problem.X_true = jointResult.X_true;
problem.X_initial = jointResult.X_initial;
problem.Y_true = jointResult.Y_true;
problem.Y_used = jointResult.Y_used;

problem.qCal = jointResult.qCal;
problem.qVal = jointResult.qVal;
problem.qCalControllerDeg = jointResult.qCalControllerDeg;
problem.qValControllerDeg = jointResult.qValControllerDeg;

problem.Bcal_true = jointResult.Bcal_true;
problem.Bcal_meas = jointResult.Bcal_meas;
problem.Bval_true = jointResult.Bval_true;

problem.nominalEval = jointResult.pre;
problem.proposedEval = jointResult.post;
end
