function result = runJointHandeyeCase(cfg, seed, initializeAXYB, selectFromJacobians)
%RUNJOINTHANDEYECASE Run one KR300 joint-kinematic + hand-eye case.
%
% result = runJointHandeyeCase(cfg, seed) performs one complete simulated
% calibration trial. cfg can be a partial struct; missing fields are filled
% from makeDefaultJointHandeyeConfig().
% Optional initializeAXYB(A_nom,B_measured) returns initial X and Y and
% starts the axes at nominal geometry, using calibration poses only.

if nargin < 1 || isempty(cfg)
    cfg = makeDefaultJointHandeyeConfig();
else
    cfg = mergeStruct(makeDefaultJointHandeyeConfig(), cfg);
end

if nargin < 2 || isempty(seed)
    seed = cfg.seed;
end

rng(seed);

model = makeKR300NominalModel();

xi_nom  = model.xi_nom;
p_nom   = model.p_nom;
w_nom   = model.w_nom;
M_fixed = model.M;
Y_true  = model.Y;
X_true  = model.X_true;

Y_used = Y_true;
if cfg.yError.enable
    dy = [cfg.yError.translation_mm; cfg.yError.rotation_deg*pi/180];
    Y_used = ExpSE3_vw(dy) * Y_true;
end

M_true = M_fixed;
if isfield(cfg,'simulatedMDHOffsets') && ~isempty(cfg.simulatedMDHOffsets)
    % Calibration always starts with the nominal model. Only the observation
    % generator sees the disturbed axes and disturbed physical home pose.
    validateattributes(cfg.simulatedMDHOffsets,{'double'},{'size',[6 4],'real','finite'});
    h = convertNominalPoEToExtendedDH(xi_nom,M_fixed);
    Qtrue = h.Q0(:,1:4)+cfg.simulatedMDHOffsets; % alpha(rad), a(mm), theta(rad), d(mm)
    F = h.Hbase;
    p_true = zeros(3,6);
    w_true = zeros(3,6);
    for k = 1:6
        F = F*DH(Qtrue(k,:),'mdf');
        p_true(:,k) = F(1:3,4);
        w_true(:,k) = F(1:3,3);
    end
    xi_true = [cross(p_true,w_true,1);w_true];
    M_true = F*h.Htool;
else
    [xi_true, p_true, w_true] = perturbJointAxes( ...
        p_nom, w_nom, cfg.axisPointStd_mm, cfg.axisDirectionStd_deg);
end

[qCal, qCalControllerDeg] = getCalibrationPoses( ...
    cfg.poseOverride.calibration, cfg.numCalibrationSamples, ...
    cfg.sampleRangeDeg);
[qVal, qValControllerDeg] = getCalibrationPoses( ...
    cfg.poseOverride.validation, cfg.numValidationSamples, ...
    cfg.sampleRangeDeg);
cfg.numCalibrationSamples = size(qCal,1);
cfg.numValidationSamples = size(qVal,1);

Bcal_true = generateMeasurements(qCal, xi_true, M_true, X_true, Y_true);
Bval_true = generateMeasurements(qVal, xi_true, M_true, X_true, Y_true);

Bcal_meas = Bcal_true;
if cfg.noise.enable
    Bcal_meas = addPoseNoise(Bcal_true, ...
        cfg.noise.sigmaTrans_mm, cfg.noise.sigmaRot_deg);
end

xi0 = xi_true + cfg.initialKinematicScale * (xi_nom - xi_true);

deltaX0 = [cfg.initialXTranslation_mm; cfg.initialXRotation_deg*pi/180];
if nargin >= 3 && ~isempty(initializeAXYB)
    xi0 = xi_nom;
    Acal = generateMeasurements(qCal, xi_nom, M_fixed, eye(4), eye(4));
    [X0, Y_used] = initializeAXYB(Acal, Bcal_meas);
else
    X0 = ExpSE3_vw(deltaX0) * X_true;
end
xi_x0 = LogSE3_vw(X0);
% Optional offline design after the shared initialization and before LM.
% Pass unweighted Jacobians, without validation data or simulated truth.
if nargin >= 4 && ~isempty(selectFromJacobians)
    Jpool = zeros(6,4*size(xi0,2)+6,size(qCal,1));
    for i = 1:size(qCal,1)
        [~,Jpool(:,:,i)] = buildOneSampleMinimalRevolute(qCal(i,:),xi0,xi_x0,M_fixed,Y_used);
    end
    selection = selectFromJacobians(Jpool);
    idx = selection.selectedIndices;
    validateattributes(idx,{'numeric'},{'vector','nonempty','integer','positive','<=',size(qCal,1)});
    assert(numel(unique(idx))==numel(idx),'Repeated selection index.');
    result.selection = selection;
    qCal = qCal(idx,:);
    qCalControllerDeg = qCalControllerDeg(idx,:);
    Bcal_true = Bcal_true(:,:,idx);
    Bcal_meas = Bcal_meas(:,:,idx);
    cfg.numCalibrationSamples = numel(idx);
end

if cfg.verbose
    fprintf('\n============================================================\n');
    fprintf('KR300 joint-kinematic + hand-eye calibration simulation\n');
    fprintf('Seed                : %d\n', seed);
    fprintf('Calibration samples : %d\n', cfg.numCalibrationSamples);
    fprintf('Validation samples  : %d\n', cfg.numValidationSamples);
    if string(cfg.solver.mode) == "kinematic_minimal_revolute"
        fprintf('Unknown dimension   : 24 (= 6x4 minimal revolute-axis params)\n');
    elseif string(cfg.solver.mode) == "joint_minimal_revolute"
        fprintf('Unknown dimension   : %d (= 6x4 minimal revolute-axis params + 6 X)\n', 30);
    else
        fprintf('Unknown dimension   : %d (= 6x6 joint twists + 6 X, unless Y is estimated)\n', 42);
    end
    fprintf('Solver mode         : %s\n', char(cfg.solver.mode));
    fprintf('Measurement noise   : %s\n', ternary(cfg.noise.enable,'ON','OFF'));
    fprintf('Y setup error       : %s\n', ternary(cfg.yError.enable,'ON','OFF'));
    fprintf('============================================================\n\n');
end

jacobianCheck.relErr = NaN;
jacobianCheck.maxColErr = NaN;
if cfg.checkJacobian
    if any(string(cfg.solver.mode) == ["joint_minimal_revolute","kinematic_minimal_revolute"])
        [jacobianCheck.relErr, jacobianCheck.maxColErr] = ...
            checkMinimalRevoluteJacobian(qCal(1,:), xi0, xi_x0, M_fixed, ...
            Y_used, cfg.jacobianCheckColumns);
        jacobianCheck.type = "minimal_revolute_30D";
    else
        [jacobianCheck.relErr, jacobianCheck.maxColErr] = ...
            checkAnalyticalJacobian(qCal(1,:), xi0, xi_x0, M_fixed, ...
            Y_used, cfg.jacobianCheckColumns);
        jacobianCheck.type = "full_twist";
    end
    if cfg.verbose
        fprintf('--- Analytical Jacobian verification (sample 1) ---\n');
        fprintf('Jacobian type            : %s\n', char(jacobianCheck.type));
        fprintf('Relative Frobenius error : %.3e\n', jacobianCheck.relErr);
        fprintf('Maximum column rel. error: %.3e\n\n', jacobianCheck.maxColErr);
    end
end

X_init = ExpSE3_vw(xi_x0);
pre = evaluateCalibration(qVal, Bval_true, xi0, X_init, ...
    xi_true, X_true, M_fixed, Y_true, Y_used);
trainPreTrue = evaluateCalibration(qCal, Bcal_true, xi0, X_init, ...
    xi_true, X_true, M_fixed, Y_true, Y_used);
trainPreMeasured = evaluateCalibration(qCal, Bcal_meas, xi0, X_init, ...
    xi_true, X_true, M_fixed, Y_true, Y_used);

if cfg.verbose
    fprintf('--- Before calibration ---\n');
    printEvaluation(pre, '%.6f');
end

[xi_est, xi_x_est, Y_est, history] = solveCalibrationByMode( ...
    qCal, Bcal_meas, xi0, xi_x0, M_fixed, Y_used, cfg);
X_est = ExpSE3_vw(xi_x_est);

post = evaluateCalibration(qVal, Bval_true, xi_est, X_est, ...
    xi_true, X_true, M_fixed, Y_true, Y_est);
trainPostTrue = evaluateCalibration(qCal, Bcal_true, xi_est, X_est, ...
    xi_true, X_true, M_fixed, Y_true, Y_est);
trainPostMeasured = evaluateCalibration(qCal, Bcal_meas, xi_est, X_est, ...
    xi_true, X_true, M_fixed, Y_true, Y_est);

if cfg.verbose
    fprintf('\n--- After calibration ---\n');
    printEvaluation(post, '%.9f');
    fprintf('--- Joint-axis parameter comparison ---\n');
    for k = 1:6
        fprintf(['Joint %d: direction error = %.6e deg, ', ...
                 'axis-point error = %.6e mm, twist-vector error = %.6e, ', ...
                 '|w|-1 = %.6e, w^T v = %.6e\n'], ...
            k, post.axisDirErr_deg(k), post.axisPointErr_mm(k), ...
            norm(xi_est(:,k)-xi_true(:,k)), ...
            post.wNormMinusOne(k), post.wDotV(k));
    end
    fprintf('\nGlobal stacked Jacobian rank at final estimate: %d / %d\n', ...
        history.finalRank, history.numParameters);
    fprintf('Global stacked Jacobian condition number      : %.3e\n', ...
        history.finalCondition);
    fprintf('Column-normalized condition number            : %.3e\n', ...
        history.finalObservabilityColumnNormalized.condition);
end

result.cfg = cfg;
result.seed = seed;
result.model = model;
result.xi_true = xi_true;
result.p_true = p_true;
result.w_true = w_true;
result.xi_initial = xi0;
result.xi_est = xi_est;
result.xi_x_initial = xi_x0;
result.xi_x_est = xi_x_est;
result.X_true = X_true;
result.X_initial = X_init;
result.X_est = X_est;
result.Y_true = Y_true;
result.Y_used = Y_used;
result.Y_est = Y_est;
result.M_fixed = M_fixed;
result.M_true = M_true;
result.qCal = qCal;
result.qVal = qVal;
result.qCalControllerDeg = qCalControllerDeg;
result.qValControllerDeg = qValControllerDeg;
result.Bcal_true = Bcal_true;
result.Bcal_meas = Bcal_meas;
result.Bval_true = Bval_true;
result.jacobianCheck = jacobianCheck;
result.pre = pre;
result.post = post;
result.trainPreTrue = trainPreTrue;
result.trainPreMeasured = trainPreMeasured;
result.trainPostTrue = trainPostTrue;
result.trainPostMeasured = trainPostMeasured;
result.history = history;
result.success = isSuccessfulRun(result);
result.summary = summarizeResult(result);

if ~cfg.keepFinalJacobian && isfield(result.history, 'finalJ')
    result.history = rmfield(result.history, 'finalJ');
end

if cfg.makePlots
    plotCaseResult(result);
end

if cfg.saveResults
    resultDir = fileparts(cfg.saveResultPath);
    if ~isempty(resultDir) && ~exist(resultDir, 'dir')
        mkdir(resultDir);
    end
    save(cfg.saveResultPath, 'result');
end
end

function printEvaluation(ev, fmt)
fprintf(['Validation mean position error : ', fmt, ' mm\n'], ev.meanPosErr_mm);
fprintf(['Validation max  position error : ', fmt, ' mm\n'], ev.maxPosErr_mm);
fprintf(['Validation mean rotation error : ', fmt, ' deg\n'], ev.meanRotErr_deg);
fprintf(['Validation max  rotation error : ', fmt, ' deg\n'], ev.maxRotErr_deg);
fprintf(['Hand-eye translation error     : ', fmt, ' mm\n'], ev.XTransErr_mm);
fprintf(['Hand-eye rotation error        : ', fmt, ' deg\n\n'], ev.XRotErr_deg);
end

function model = makeKR300NominalModel()
p = [ ...
       0,  330,  330,    0, 1550,    0; ...
       0,    0,    0,    0,    0,    0; ...
       0,  645, 1795, 1910, 1910, 1910];

w = [ ...
       0, 0, 0,-1, 0,-1; ...
       0, 1, 1, 0, 1, 0; ...
      -1, 0, 0, 0, 0, 0];

xi = zeros(6,6);
for k = 1:6
    w(:,k) = w(:,k)/norm(w(:,k));
    xi(:,k) = [cross(p(:,k),w(:,k)); w(:,k)];
end

Y = [1,0,0,3000; ...
     0,1,0,-2800; ...
     0,0,1,1200; ...
     0,0,0,1];

X_true = [0,0,-1,-200; ...
          0,1, 0,   0; ...
          1,0, 0, 600; ...
          0,0, 0,   1];

M = [0, 0, 1, 1790; ...
     0, 1, 0,   0; ...
    -1, 0, 0, 1910; ...
     0, 0, 0,   1];

model.p_nom = p;
model.w_nom = w;
model.xi_nom = xi;
model.Y = Y;
model.X_true = X_true;
model.M = M;
model.T_BS0 = M * X_true;
end

function [xi_true,p_true,w_true] = perturbJointAxes(p_nom,w_nom,sigmaP,sigmaDirDeg)
n = size(p_nom,2);
p_true = zeros(size(p_nom));
w_true = zeros(size(w_nom));
xi_true = zeros(6,n);
sigmaDir = sigmaDirDeg*pi/180;

for k = 1:n
    dp = sigmaP*randn(3,1);
    dphi = sigmaDir*randn(3,1);
    Rpert = ExpSO3(dphi);

    wk = Rpert*w_nom(:,k);
    wk = wk/norm(wk);
    pk = p_nom(:,k) + dp;

    p_true(:,k) = pk;
    w_true(:,k) = wk;
    xi_true(:,k) = [cross(pk,wk); wk];
end
end

function [q,qControllerDeg] = sampleKR300JointAngles(N,rangeDeg)
qControllerDeg = zeros(N,6);
for k = 1:6
    lo = rangeDeg(k,1);
    hi = rangeDeg(k,2);
    qControllerDeg(:,k) = lo + (hi-lo)*rand(N,1);
end
q = controllerDegToKR300PoE(qControllerDeg);
end

function [q,qControllerDeg] = getCalibrationPoses(poseOverride,N,rangeDeg)
if poseOverride.enable
    if ~isempty(poseOverride.qControllerDeg)
        qControllerDeg = poseOverride.qControllerDeg;
        q = controllerDegToKR300PoE(qControllerDeg);
    elseif ~isempty(poseOverride.q)
        q = poseOverride.q;
        qControllerDeg = poeToControllerDeg(q);
    else
        error('Pose override is enabled, but no q or qControllerDeg was supplied.');
    end
else
    [q,qControllerDeg] = sampleKR300JointAngles(N,rangeDeg);
end
end

function q = controllerDegToKR300PoE(qControllerDeg)
qDeg = qControllerDeg;
qDeg(:,2) = qDeg(:,2) + 90;
qDeg(:,3) = qDeg(:,3) - 90;
q = qDeg*pi/180;
end

function qControllerDeg = poeToControllerDeg(q)
qControllerDeg = q*180/pi;
qControllerDeg(:,2) = qControllerDeg(:,2) - 90;
qControllerDeg(:,3) = qControllerDeg(:,3) + 90;
end

function B = generateMeasurements(q,xi,M,X,Y)
N = size(q,1);
B = zeros(4,4,N);
Yinv = Y \ eye(4);
for i = 1:N
    P = eye(4);
    for k = 1:size(xi,2)
        P = P * ExpSE3_vw(xi(:,k)*q(i,k));
    end
    B(:,:,i) = Yinv * P * M * X;
end
end

function Bn = addPoseNoise(B,sigmaTrans_mm,sigmaRot_deg)
Bn = B;
sigmaRot = sigmaRot_deg*pi/180;
for i = 1:size(B,3)
    eta = [sigmaTrans_mm*randn(3,1); sigmaRot*randn(3,1)];
    Bn(:,:,i) = ExpSE3_vw(eta) * B(:,:,i);
end
end

function [xi_est,xi_x_est,Y_est,history] = solveCalibrationByMode( ...
    q,Bmeas,xi0,xi_x0,M,Y,cfg)

n = size(xi0,2);
mode = string(cfg.solver.mode);
Y_est = Y;

switch mode
    case "joint"
        activeMask = true(6*n+6,1);
        [xi_est,xi_x_est,history] = solveJointKinematicHandEye( ...
            q,Bmeas,xi0,xi_x0,M,Y,cfg,activeMask,"joint");

    case {"joint_minimal_revolute", "kinematic_minimal_revolute"}
        [xi_est,xi_x_est,history] = solveJointKinematicHandEyeMinimalRevolute( ...
            q,Bmeas,xi0,xi_x0,M,Y,cfg,mode);

    case "joint_y"
        prior = makeYPriorConfig(false,Y,cfg);
        [xi_est,xi_x_est,Y_est,history] = solveJointKinematicHandEyeY( ...
            q,Bmeas,xi0,xi_x0,M,Y,cfg,prior,"joint_y");

    case "joint_y_prior"
        prior = makeYPriorConfig(true,Y,cfg);
        [xi_est,xi_x_est,Y_est,history] = solveJointKinematicHandEyeY( ...
            q,Bmeas,xi0,xi_x0,M,Y,cfg,prior,"joint_y_prior");

    case "kinematic_only"
        activeMask = [true(6*n,1); false(6,1)];
        [xi_est,xi_x_est,history] = solveJointKinematicHandEye( ...
            q,Bmeas,xi0,xi_x0,M,Y,cfg,activeMask,"kinematic_only");

    case "handeye_only"
        activeMask = [false(6*n,1); true(6,1)];
        [xi_est,xi_x_est,history] = solveJointKinematicHandEye( ...
            q,Bmeas,xi0,xi_x0,M,Y,cfg,activeMask,"handeye_only");

    case "sequential_kinematic_handeye"
        maskXi = [true(6*n,1); false(6,1)];
        maskX = [false(6*n,1); true(6,1)];
        [xi_mid,xi_x_mid,h1] = solveJointKinematicHandEye( ...
            q,Bmeas,xi0,xi_x0,M,Y,cfg,maskXi,"sequential stage 1: kinematic");
        [xi_est,xi_x_est,h2] = solveJointKinematicHandEye( ...
            q,Bmeas,xi_mid,xi_x_mid,M,Y,cfg,maskX,"sequential stage 2: handeye");
        history = combineStageHistories(h1,h2,mode);

    case "sequential_handeye_kinematic"
        maskX = [false(6*n,1); true(6,1)];
        maskXi = [true(6*n,1); false(6,1)];
        [xi_mid,xi_x_mid,h1] = solveJointKinematicHandEye( ...
            q,Bmeas,xi0,xi_x0,M,Y,cfg,maskX,"sequential stage 1: handeye");
        [xi_est,xi_x_est,h2] = solveJointKinematicHandEye( ...
            q,Bmeas,xi_mid,xi_x_mid,M,Y,cfg,maskXi,"sequential stage 2: kinematic");
        history = combineStageHistories(h1,h2,mode);

    case "none"
        xi_est = xi0;
        xi_x_est = xi_x0;
        W6 = diag([ones(1,3)/cfg.characteristicLength, ones(1,3)]);
        [rFinal,JFinal] = buildGlobalSystem(q,Bmeas,xi_est,xi_x_est,M,Y,W6);
        history = emptyHistory("none");
        history.finalObservabilityRaw = evaluateObservability(JFinal);
        history.finalObservabilityColumnNormalized = ...
            evaluateObservability(normalizeJacobianColumns(JFinal));
        history.finalRank = history.finalObservabilityRaw.rank;
        history.finalCondition = history.finalObservabilityRaw.condition;
        history.numParameters = size(JFinal,2);
        history.numActiveParameters = 0;
        history.finalJ = JFinal;
        history.finalResidual = rFinal;
        history.finalCost = 0.5*(rFinal'*rFinal);

    otherwise
        error('Unknown solver mode: %s', mode);
end
end

function [xi_est,xi_x_est,history] = solveJointKinematicHandEye( ...
    q,Bmeas,xi0,xi_x0,M,Y,cfg,activeMask,stageLabel)

if nargin < 8 || isempty(activeMask)
    activeMask = true(6*size(xi0,2)+6,1);
end
if nargin < 9
    stageLabel = "joint";
end

xi = xi0;
xi_x = xi_x0;
lambda = cfg.initialLambda;
W6 = diag([ones(1,3)/cfg.characteristicLength, ones(1,3)]);

history = emptyHistory(stageLabel);
history.numActiveParameters = sum(activeMask);

if cfg.verbose
    fprintf('--- Adaptive LM optimization: %s ---\n', char(stageLabel));
end

for iter = 1:cfg.maxIterations
    [r,J] = buildGlobalSystem(q,Bmeas,xi,xi_x,M,Y,W6);
    Ja = J(:,activeMask);
    cost = 0.5*(r'*r);

    H = Ja'*Ja;
    g = Ja'*r;
    D = diag(max(diag(H),1e-12));

    accepted = false;
    deltaActive = zeros(sum(activeMask),1);
    delta = zeros(size(J,2),1);
    candidateCost = cost;

    for trial = 1:cfg.maxLMTrials
        deltaActive = (H + lambda*D) \ g;
        delta(:) = 0;
        delta(activeMask) = deltaActive;

        xiCandidate = xi + reshape(delta(1:6*size(xi,2)),6,[]);
        xi_xCandidate = xi_x + delta(6*size(xi,2)+1:end);

        rCandidate = buildGlobalResidual(q,Bmeas,xiCandidate, ...
            xi_xCandidate,M,Y,W6);
        candidateCost = 0.5*(rCandidate'*rCandidate);

        if candidateCost < cost
            xi = xiCandidate;
            xi_x = xi_xCandidate;
            lambda = max(lambda/3,1e-12);
            accepted = true;
            break;
        else
            lambda = min(lambda*10,1e12);
        end
    end

    obs = evaluateObservability(Ja);

    history.cost(end+1,1) = cost;
    history.stepNorm(end+1,1) = norm(deltaActive);
    history.lambda(end+1,1) = lambda;
    history.rank(end+1,1) = obs.rank;
    history.condition(end+1,1) = obs.condition;
    history.accepted(end+1,1) = accepted;

    if cfg.verbose
        fprintf(['Iter %2d | cost %.3e -> %.3e | ||d|| %.3e | ', ...
                 'lambda %.3e | rank %d/%d | %s\n'], ...
            iter, cost, candidateCost, norm(deltaActive), lambda, obs.rank, ...
            sum(activeMask), ternary(accepted,'accepted','rejected'));
    end

    if ~accepted
        history.stopReason = "no_descending_step";
        if cfg.verbose
            warning('LM failed to find a descending step. Iteration stopped.');
        end
        break;
    end

    if norm(deltaActive) < cfg.stepTolerance
        history.stopReason = "step_tolerance";
        if cfg.verbose
            fprintf('Stop: parameter increment is below tolerance.\n');
        end
        break;
    end

    if abs(cost-candidateCost)/max(cost,eps) < cfg.costTolerance
        history.stopReason = "cost_tolerance";
        if cfg.verbose
            fprintf('Stop: relative objective decrease is below tolerance.\n');
        end
        break;
    end
end

[rFinal,JFinal] = buildGlobalSystem(q,Bmeas,xi,xi_x,M,Y,W6);
JFinalActive = JFinal(:,activeMask);
history.finalObservabilityRaw = evaluateObservability(JFinalActive);
history.finalObservabilityColumnNormalized = ...
    evaluateObservability(normalizeJacobianColumns(JFinalActive));
history.finalRank = history.finalObservabilityRaw.rank;
history.finalCondition = history.finalObservabilityRaw.condition;
history.numParameters = size(JFinalActive,2);
history.numActiveParameters = sum(activeMask);
history.activeMask = activeMask;
history.finalJ = JFinalActive;
history.finalResidual = rFinal;
history.finalCost = 0.5*(rFinal'*rFinal);

xi_est = xi;
xi_x_est = xi_x;
end

function [xi_est,xi_x_est,history] = solveJointKinematicHandEyeMinimalRevolute( ...
    q,Bmeas,xi0,xi_x0,M,Y,cfg,stageLabel)
%SOLVEJOINTKINEMATICHANDEYEMINIMALREVOLUTE
% Jointly estimate six physical revolute axes and hand-eye X with a
% 4-DOF local coordinate for each revolute axis.
%
% For xi_k=[v_k;w_k], a physical zero-pitch revolute axis satisfies
%       ||w_k|| = 1,    w_k^T v_k = 0.
% The local axis increment is
%       delta a_k = [delta rho_1, delta rho_2,
%                    delta phi_1, delta phi_2]^T,
% where the first two components translate the axis in the plane normal
% to w_k and the last two rotate the axis by an infinitesimal rotation
% whose axis is also normal to w_k. Therefore each joint contributes four
% independent geometric degrees of freedom rather than six unconstrained
% twist-vector components.
%
% The exact retraction used below keeps every iterate on the physical
% revolute-axis manifold, avoiding drift in ||w|| and w^T v.

if nargin < 8
    stageLabel = "joint_minimal_revolute";
end

xi = canonicalizeRevoluteTwists(xi0);
xi_x = xi_x0;
lambda = cfg.initialLambda;
W6 = diag([ones(1,3)/cfg.characteristicLength, ones(1,3)]);

n = size(xi,2);
active = [true(4*n,1); repmat(stageLabel ~= "kinematic_minimal_revolute",6,1)];
numParameters = nnz(active);
history = emptyHistory(stageLabel);
history.numActiveParameters = numParameters;
history.parameterization = "minimal_revolute_axis_4d_plus_X_6d";
if stageLabel == "kinematic_minimal_revolute"
    history.parameterization = "minimal_revolute_axis_4d_fixed_X";
end
history.axisDofPerJoint = 4;

if cfg.verbose
    fprintf('--- Adaptive LM optimization: %s ---\n', char(stageLabel));
    fprintf('Minimal revolute parameterization: %d active parameters\n',numParameters);
end

for iter = 1:cfg.maxIterations
    [r,J] = buildGlobalSystemMinimalRevolute(q,Bmeas,xi,xi_x,M,Y,W6);
    J = J(:,active);
    cost = 0.5*(r'*r);

    H = J'*J;
    g = J'*r;
    D = diag(max(diag(H),1e-12));

    accepted = false;
    delta = zeros(4*n+6,1);
    candidateCost = cost;

    for trial = 1:cfg.maxLMTrials
        delta(active) = (H + lambda*D) \ g;

        deltaAxis = reshape(delta(1:4*n),4,n);
        xiCandidate = retractRevoluteTwists(xi,deltaAxis);
        xi_xCandidate = xi_x + delta(4*n+1:4*n+6);

        rCandidate = buildGlobalResidual(q,Bmeas,xiCandidate, ...
            xi_xCandidate,M,Y,W6);
        candidateCost = 0.5*(rCandidate'*rCandidate);

        if candidateCost < cost
            xi = xiCandidate;
            xi_x = xi_xCandidate;
            lambda = max(lambda/3,1e-12);
            accepted = true;
            break;
        else
            lambda = min(lambda*10,1e12);
        end
    end

    obs = evaluateObservability(J);

    history.cost(end+1,1) = cost;
    history.stepNorm(end+1,1) = norm(delta);
    history.lambda(end+1,1) = lambda;
    history.rank(end+1,1) = obs.rank;
    history.condition(end+1,1) = obs.condition;
    history.accepted(end+1,1) = accepted;

    if cfg.verbose
        fprintf(['Iter %2d | cost %.3e -> %.3e | ||d|| %.3e | ', ...
                 'lambda %.3e | rank %d/%d | %s\n'], ...
            iter, cost, candidateCost, norm(delta), lambda, obs.rank, ...
            numParameters, ternary(accepted,'accepted','rejected'));
    end

    if ~accepted
        history.stopReason = "no_descending_step";
        if cfg.verbose
            warning('Minimal-revolute LM failed to find a descending step.');
        end
        break;
    end

    if norm(delta) < cfg.stepTolerance
        history.stopReason = "step_tolerance";
        if cfg.verbose
            fprintf('Stop: parameter increment is below tolerance.\n');
        end
        break;
    end

    if abs(cost-candidateCost)/max(cost,eps) < cfg.costTolerance
        history.stopReason = "cost_tolerance";
        if cfg.verbose
            fprintf('Stop: relative objective decrease is below tolerance.\n');
        end
        break;
    end
end

[rFinal,JFinal] = buildGlobalSystemMinimalRevolute( ...
    q,Bmeas,xi,xi_x,M,Y,W6);
JFinal = JFinal(:,active);
history.finalObservabilityRaw = evaluateObservability(JFinal);
history.finalObservabilityColumnNormalized = ...
    evaluateObservability(normalizeJacobianColumns(JFinal));
history.finalRank = history.finalObservabilityRaw.rank;
history.finalCondition = history.finalObservabilityRaw.condition;
history.numParameters = size(JFinal,2);
history.numActiveParameters = size(JFinal,2);
history.activeMask = active;
history.finalJ = JFinal;
history.finalResidual = rFinal;
history.finalCost = 0.5*(rFinal'*rFinal);

% Physical-constraint diagnostics at the final estimate.
history.finalMaxAbsWNormMinusOne = 0;
history.finalMaxAbsWDotV = 0;
for k = 1:n
    vk = xi(1:3,k);
    wk = xi(4:6,k);
    history.finalMaxAbsWNormMinusOne = max( ...
        history.finalMaxAbsWNormMinusOne, abs(norm(wk)-1));
    history.finalMaxAbsWDotV = max( ...
        history.finalMaxAbsWDotV, abs(dot(wk,vk)));
end

xi_est = xi;
xi_x_est = xi_x;
end

function [xi_est,xi_x_est,Y_est,history] = solveJointKinematicHandEyeY( ...
    q,Bmeas,xi0,xi_x0,M,Y0,cfg,yPrior,stageLabel)

xi = xi0;
xi_x = xi_x0;
Y = Y0;
lambda = cfg.initialLambda;
W6 = diag([ones(1,3)/cfg.characteristicLength, ones(1,3)]);

history = emptyHistory(stageLabel);
history.numActiveParameters = 6*size(xi0,2) + 12;

if cfg.verbose
    fprintf('--- Adaptive LM optimization: %s ---\n', char(stageLabel));
end

for iter = 1:cfg.maxIterations
    [r,J] = buildGlobalSystemWithY(q,Bmeas,xi,xi_x,M,Y,W6,yPrior);
    cost = 0.5*(r'*r);

    H = J'*J;
    g = J'*r;
    D = diag(max(diag(H),1e-12));

    accepted = false;
    delta = zeros(size(J,2),1);
    candidateCost = cost;

    for trial = 1:cfg.maxLMTrials
        delta = (H + lambda*D) \ g;

        n = size(xi,2);
        xiCandidate = xi + reshape(delta(1:6*n),6,[]);
        xi_xCandidate = xi_x + delta(6*n+1:6*n+6);
        yDelta = delta(6*n+7:6*n+12);
        YCandidate = ExpSE3_vw(yDelta) * Y;

        rCandidate = buildGlobalResidualWithY(q,Bmeas,xiCandidate, ...
            xi_xCandidate,M,YCandidate,W6,yPrior);
        candidateCost = 0.5*(rCandidate'*rCandidate);

        if candidateCost < cost
            xi = xiCandidate;
            xi_x = xi_xCandidate;
            Y = YCandidate;
            lambda = max(lambda/3,1e-12);
            accepted = true;
            break;
        else
            lambda = min(lambda*10,1e12);
        end
    end

    obs = evaluateObservability(J);

    history.cost(end+1,1) = cost;
    history.stepNorm(end+1,1) = norm(delta);
    history.lambda(end+1,1) = lambda;
    history.rank(end+1,1) = obs.rank;
    history.condition(end+1,1) = obs.condition;
    history.accepted(end+1,1) = accepted;

    if cfg.verbose
        fprintf(['Iter %2d | cost %.3e -> %.3e | ||d|| %.3e | ', ...
                 'lambda %.3e | rank %d/%d | %s\n'], ...
            iter, cost, candidateCost, norm(delta), lambda, obs.rank, ...
            size(J,2), ternary(accepted,'accepted','rejected'));
    end

    if ~accepted
        history.stopReason = "no_descending_step";
        if cfg.verbose
            warning('LM failed to find a descending step. Iteration stopped.');
        end
        break;
    end

    if norm(delta) < cfg.stepTolerance
        history.stopReason = "step_tolerance";
        if cfg.verbose
            fprintf('Stop: parameter increment is below tolerance.\n');
        end
        break;
    end

    if abs(cost-candidateCost)/max(cost,eps) < cfg.costTolerance
        history.stopReason = "cost_tolerance";
        if cfg.verbose
            fprintf('Stop: relative objective decrease is below tolerance.\n');
        end
        break;
    end
end

[rFinal,JFinal] = buildGlobalSystemWithY(q,Bmeas,xi,xi_x,M,Y,W6,yPrior);
history.finalObservabilityRaw = evaluateObservability(JFinal);
history.finalObservabilityColumnNormalized = ...
    evaluateObservability(normalizeJacobianColumns(JFinal));
history.finalRank = history.finalObservabilityRaw.rank;
history.finalCondition = history.finalObservabilityRaw.condition;
history.numParameters = size(JFinal,2);
history.numActiveParameters = size(JFinal,2);
history.finalJ = JFinal;
history.finalResidual = rFinal;
history.finalCost = 0.5*(rFinal'*rFinal);
history.yPrior = yPrior;

xi_est = xi;
xi_x_est = xi_x;
Y_est = Y;
end

function history = emptyHistory(method)
history.method = string(method);
history.cost = [];
history.stepNorm = [];
history.lambda = [];
history.rank = [];
history.condition = [];
history.accepted = [];
history.stopReason = "max_iterations";
history.numActiveParameters = NaN;
end

function history = combineStageHistories(h1,h2,method)
history = h2;
history.method = string(method);
history.stage1 = h1;
history.stage2 = h2;
history.cost = [h1.cost; h2.cost];
history.stepNorm = [h1.stepNorm; h2.stepNorm];
history.lambda = [h1.lambda; h2.lambda];
history.rank = [h1.rank; h2.rank];
history.condition = [h1.condition; h2.condition];
history.accepted = [h1.accepted; h2.accepted];
history.stopReason = h2.stopReason;
history.numActiveParameters = h2.numActiveParameters;
end

function yPrior = makeYPriorConfig(enable,Y0,cfg)
yPrior.enable = enable;
yPrior.Y0 = Y0;
yPrior.sigmaTrans_mm = cfg.yEstimation.prior.sigmaTrans_mm;
yPrior.sigmaRot_deg = cfg.yEstimation.prior.sigmaRot_deg;
yPrior.sigmaRot_rad = yPrior.sigmaRot_deg*pi/180;
end

function [r,J] = buildGlobalSystem(q,Bmeas,xi,xi_x,M,Y,W6)
N = size(q,1);
n = size(xi,2);
r = zeros(6*N,1);
J = zeros(6*N,6*n+6);

for i = 1:N
    [Bi,Ji] = buildOneSample(q(i,:),xi,xi_x,M,Y);
    ri = LogSE3_vw(Bmeas(:,:,i) / Bi);

    rows = 6*i-5:6*i;
    r(rows) = W6*ri;
    J(rows,:) = W6*Ji;
end
end

function [r,J] = buildGlobalSystemMinimalRevolute(q,Bmeas,xi,xi_x,M,Y,W6)
%BUILDGLOBALSYSTEMMINIMALREVOLUTE Weighted residual/Jacobian for the
% 4-DOF-per-axis physical revolute parameterization.

N = size(q,1);
n = size(xi,2);
r = zeros(6*N,1);
J = zeros(6*N,4*n+6);

for i = 1:N
    [Bi,Ji] = buildOneSampleMinimalRevolute(q(i,:),xi,xi_x,M,Y);
    ri = LogSE3_vw(Bmeas(:,:,i) / Bi);

    rows = 6*i-5:6*i;
    r(rows) = W6*ri;
    J(rows,:) = W6*Ji;
end
end

function [B,Jmin] = buildOneSampleMinimalRevolute(qi,xi,xi_x,M,Y)
% Start from the verified 6D-twist differential and project each joint
% block onto the 4D tangent space of the physical revolute-axis manifold.
[B,Jfull] = buildOneSample(qi,xi,xi_x,M,Y);

n = size(xi,2);
Jmin = zeros(6,4*n+6);
for k = 1:n
    Nk = revoluteAxisTangentMap(xi(:,k)); % 6x4
    Jfullk = Jfull(:,6*k-5:6*k);
    Jmin(:,4*k-3:4*k) = Jfullk * Nk;
end
Jmin(:,4*n+1:4*n+6) = Jfull(:,6*n+1:6*n+6);
end

function N = revoluteAxisTangentMap(xi)
%REVOLUTEAXISTANGENTMAP Map a 4D local axis perturbation to delta xi.
%
% Local coordinate order:
%   [delta rho_1; delta rho_2; delta phi_1; delta phi_2]
% where E=[e1 e2] spans the plane normal to w.
%
% For axis translation delta p = E*delta rho:
%   delta v = delta p x w = -[w]x E delta rho, delta w = 0.
% For a rigid small rotation delta phi = E*delta phi_2d:
%   delta v = delta phi x v = -[v]x E delta phi_2d,
%   delta w = delta phi x w = -[w]x E delta phi_2d.

[xic,~,w,E] = canonicalizeOneRevoluteTwist(xi);
v = xic(1:3);

Ntrans = [-hat3(w)*E; zeros(3,2)];
Nrot   = [-hat3(v)*E; -hat3(w)*E];
N = [Ntrans, Nrot];
end

function xiOut = retractRevoluteTwists(xiIn,deltaAxis)
%RETRACTREVOLUTETWISTS Exact manifold-preserving retraction for all axes.
%
% The orientation increment rotates both the closest axis point p and the
% unit direction w. The translational increment then moves the rotated axis
% in the rotated normal-plane basis. Consequently ||w||=1 and w^T v=0 are
% maintained to machine precision after every accepted LM step.

n = size(xiIn,2);
if ~isequal(size(deltaAxis),[4,n])
    error('deltaAxis must be 4-by-n, with one 4D increment per joint.');
end

xiOut = zeros(size(xiIn));
for k = 1:n
    [~,p,w,E] = canonicalizeOneRevoluteTwist(xiIn(:,k));

    drho = deltaAxis(1:2,k);
    dalpha = deltaAxis(3:4,k);

    dphi = E*dalpha;
    R = ExpSO3(dphi);

    wNew = R*w;
    wNew = wNew/norm(wNew);
    pRot = R*p;
    ENew = R*E;
    pNew = pRot + ENew*drho;

    % Remove any tiny numerical component along the axis direction.
    pNew = pNew - wNew*(wNew.'*pNew);
    vNew = cross(pNew,wNew);
    xiOut(:,k) = [vNew;wNew];
end
end

function xiOut = canonicalizeRevoluteTwists(xiIn)
%CANONICALIZEREVOLUTETWISTS Project each input twist onto a physical
% unit, zero-pitch revolute-axis representation while preserving its axis
% line as closely as possible.

xiOut = zeros(size(xiIn));
for k = 1:size(xiIn,2)
    xiOut(:,k) = canonicalizeOneRevoluteTwist(xiIn(:,k));
end
end

function [xiOut,p,w,E] = canonicalizeOneRevoluteTwist(xi)
vRaw = xi(1:3);
wRaw = xi(4:6);
s = norm(wRaw);
if s < 1e-12
    error('Invalid revolute twist: angular part is nearly zero.');
end

% The closest point of the represented screw axis to the origin is
% p = (w x v)/||w||^2. After normalizing w, rebuild v=p x w so the
% representation satisfies ||w||=1 and w^T v=0 exactly.
p = cross(wRaw,vRaw)/(s^2);
w = wRaw/s;
p = p - w*(w.'*p);
v = cross(p,w);
xiOut = [v;w];
E = normalPlaneBasis(w);
end

function E = normalPlaneBasis(w)
%NORMALPLANEBASIS Deterministic orthonormal basis of w^perp.
w = w(:)/norm(w);
[~,idx] = min(abs(w));
a = zeros(3,1);
a(idx) = 1;
e1 = cross(w,a);
e1 = e1/norm(e1);
e2 = cross(w,e1);
e2 = e2/norm(e2);
E = [e1,e2];
end

function [r,J] = buildGlobalSystemWithY(q,Bmeas,xi,xi_x,M,Y,W6,yPrior)
N = size(q,1);
n = size(xi,2);
numPriorRows = 6 * double(yPrior.enable);
r = zeros(6*N+numPriorRows,1);
J = zeros(6*N+numPriorRows,6*n+12);

for i = 1:N
    [Bi,Ji] = buildOneSample(q(i,:),xi,xi_x,M,Y);
    ri = LogSE3_vw(Bmeas(:,:,i) / Bi);

    rows = 6*i-5:6*i;
    r(rows) = W6*ri;
    J(rows,1:6*n+6) = W6*Ji;
    J(rows,6*n+7:6*n+12) = W6*jacobianYLeftPerturbation(Y);
end

if yPrior.enable
    rows = 6*N+1:6*N+6;
    [rPrior,JPrior] = buildYPriorResidual(Y,yPrior);
    r(rows) = rPrior;
    J(rows,6*n+7:6*n+12) = JPrior;
end
end

function r = buildGlobalResidualWithY(q,Bmeas,xi,xi_x,M,Y,W6,yPrior)
N = size(q,1);
numPriorRows = 6 * double(yPrior.enable);
r = zeros(6*N+numPriorRows,1);
for i = 1:N
    Bi = predictOneSample(q(i,:),xi,xi_x,M,Y);
    ri = LogSE3_vw(Bmeas(:,:,i) / Bi);
    r(6*i-5:6*i) = W6*ri;
end

if yPrior.enable
    rows = 6*N+1:6*N+6;
    r(rows) = buildYPriorResidual(Y,yPrior);
end
end

function Jy = jacobianYLeftPerturbation(Y)
Jy = -Adjoint_vw(Y \ eye(4));
end

function [rPrior,JPrior] = buildYPriorResidual(Y,yPrior)
rY = LogSE3_vw(yPrior.Y0 / Y);
W = diag([ones(1,3)/yPrior.sigmaTrans_mm, ...
          ones(1,3)/yPrior.sigmaRot_rad]);
rPrior = W*rY;
JPrior = W;
end

function r = buildGlobalResidual(q,Bmeas,xi,xi_x,M,Y,W6)
N = size(q,1);
r = zeros(6*N,1);
for i = 1:N
    Bi = predictOneSample(q(i,:),xi,xi_x,M,Y);
    ri = LogSE3_vw(Bmeas(:,:,i) / Bi);
    r(6*i-5:6*i) = W6*ri;
end
end

function [B,J] = buildOneSample(qi,xi,xi_x,M,Y)
n = size(xi,2);
Yinv = Y \ eye(4);
prefix = Yinv;
J = zeros(6,6*n+6);

for k = 1:n
    Jlocal = qi(k) * LeftJacobianSE3_vw(xi(:,k)*qi(k));
    J(:,6*k-5:6*k) = Adjoint_vw(prefix) * Jlocal;

    Gk = ExpSE3_vw(xi(:,k)*qi(k));
    prefix = prefix * Gk;
end

H = prefix * M;
Jx = Adjoint_vw(H) * LeftJacobianSE3_vw(xi_x);
J(:,6*n+1:6*n+6) = Jx;

B = H * ExpSE3_vw(xi_x);
end

function B = predictOneSample(qi,xi,xi_x,M,Y)
P = eye(4);
for k = 1:size(xi,2)
    P = P * ExpSE3_vw(xi(:,k)*qi(k));
end
B = Y \ (P * M * ExpSE3_vw(xi_x));
end

function [relErr,maxColErr] = checkMinimalRevoluteJacobian( ...
    qi,xi,xi_x,M,Y,maxCols)
%CHECKMINIMALREVOLUTEJACOBIAN Finite-difference verification of the
% projected 30D Jacobian and the exact axis retraction.

xi = canonicalizeRevoluteTwists(xi);
[B0,Jana] = buildOneSampleMinimalRevolute(qi,xi,xi_x,M,Y);
numCols = min(size(Jana,2),maxCols);
Jnum = zeros(6,numCols);
colErr = zeros(numCols,1);

n = size(xi,2);
for j = 1:numCols
    xiP = xi;
    xP = xi_x;

    if j <= 4*n
        k = ceil(j/4);
        c = mod(j-1,4)+1;
        dAxis = zeros(4,n);
        if c <= 2
            h = 1e-5; % mm axis translation
        else
            h = 1e-8; % rad axis rotation
        end
        dAxis(c,k) = h;
        xiP = retractRevoluteTwists(xi,dAxis);
    else
        c = j-4*n;
        h = chooseFiniteDifferenceStep(c);
        xP(c) = xP(c) + h;
    end

    BP = predictOneSample(qi,xiP,xP,M,Y);
    Jnum(:,j) = LogSE3_vw(BP / B0) / h;
    colErr(j) = norm(Jnum(:,j)-Jana(:,j)) / max(norm(Jana(:,j)),1e-12);
end

relErr = norm(Jnum-Jana(:,1:numCols),'fro') / ...
         max(norm(Jana(:,1:numCols),'fro'),1e-12);
maxColErr = max(colErr);
end

function [relErr,maxColErr] = checkAnalyticalJacobian(qi,xi,xi_x,M,Y,maxCols)
[B0,Jana] = buildOneSample(qi,xi,xi_x,M,Y);
numCols = min(size(Jana,2),maxCols);
Jnum = zeros(6,numCols);
colErr = zeros(numCols,1);

n = size(xi,2);
for j = 1:numCols
    xiP = xi;
    xP = xi_x;

    if j <= 6*n
        k = ceil(j/6);
        c = mod(j-1,6)+1;
        h = chooseFiniteDifferenceStep(c);
        xiP(c,k) = xiP(c,k) + h;
    else
        c = j-6*n;
        h = chooseFiniteDifferenceStep(c);
        xP(c) = xP(c) + h;
    end

    BP = predictOneSample(qi,xiP,xP,M,Y);
    Jnum(:,j) = LogSE3_vw(BP / B0) / h;
    colErr(j) = norm(Jnum(:,j)-Jana(:,j)) / max(norm(Jana(:,j)),1e-12);
end

relErr = norm(Jnum-Jana(:,1:numCols),'fro') / ...
         max(norm(Jana(:,1:numCols),'fro'),1e-12);
maxColErr = max(colErr);
end

function h = chooseFiniteDifferenceStep(componentIndex)
if componentIndex <= 3
    h = 1e-5;
else
    h = 1e-8;
end
end

function out = evaluateCalibration(q,Btrue,xiEst,XEst,xiTrue,XTrue,M,Ytrue,Yused)
N = size(q,1);
Bpred = generateMeasurements(q,xiEst,M,XEst,Yused);

posErr = zeros(N,1);
rotErr = zeros(N,1);
for i = 1:N
    Terr = Btrue(:,:,i) / Bpred(:,:,i);
    posErr(i) = norm(Terr(1:3,4));
    rotErr(i) = rotationAngleDeg(Terr(1:3,1:3));
end

TXerr = XTrue \ XEst;
out.XTransErr_mm = norm(TXerr(1:3,4));
out.XRotErr_deg = rotationAngleDeg(TXerr(1:3,1:3));

out.posErr_mm = posErr;
out.rotErr_deg = rotErr;
out.meanPosErr_mm = mean(posErr);
out.meanObservedPointErr_mm = mean(vecnorm(Btrue(1:3,4,:)-Bpred(1:3,4,:),2,1),'all');
out.maxPosErr_mm = max(posErr);
out.meanRotErr_deg = mean(rotErr);
out.maxRotErr_deg = max(rotErr);

out.axisDirErr_deg = zeros(6,1);
out.axisPointErr_mm = zeros(6,1);
out.twistVectorErr = zeros(6,1);
out.wNorm = zeros(6,1);
out.wNormMinusOne = zeros(6,1);
out.wDotV = zeros(6,1);

for k = 1:6
    ve = xiEst(1:3,k);
    weRaw = xiEst(4:6,k);
    vt = xiTrue(1:3,k);
    wtRaw = xiTrue(4:6,k);

    out.twistVectorErr(k) = norm(xiEst(:,k)-xiTrue(:,k));
    out.wNorm(k) = norm(weRaw);
    out.wNormMinusOne(k) = out.wNorm(k) - 1;
    out.wDotV(k) = dot(weRaw, ve);

    we = weRaw/norm(weRaw);
    wt = wtRaw/norm(wtRaw);
    c = min(1,max(-1,dot(we,wt)));
    out.axisDirErr_deg(k) = acos(c)*180/pi;

    pe = cross(we,ve)/(norm(we)^2);
    pt = cross(wt,vt)/(norm(wt)^2);
    out.axisPointErr_mm(k) = norm(pe-pt);
end

out.meanAxisDirErr_deg = mean(out.axisDirErr_deg);
out.maxAxisDirErr_deg = max(out.axisDirErr_deg);
out.meanAxisPointErr_mm = mean(out.axisPointErr_mm);
out.maxAxisPointErr_mm = max(out.axisPointErr_mm);
out.maxAbsWNormMinusOne = max(abs(out.wNormMinusOne));
out.maxAbsWDotV = max(abs(out.wDotV));
out.YDifference = Ytrue \ Yused;
out.YTransErr_mm = norm(out.YDifference(1:3,4));
out.YRotErr_deg = rotationAngleDeg(out.YDifference(1:3,1:3));
end

function obs = evaluateObservability(J)
s = svd(J,'econ');
if isempty(s)
    obs.rank = 0;
    obs.condition = Inf;
    obs.minSingular = 0;
    obs.maxSingular = 0;
    obs.logDetJtJ = -Inf;
    return;
end

tolRank = max(size(J))*eps(max(s));
obs.rank = sum(s > tolRank);
obs.condition = s(1)/max(s(end),eps);
obs.minSingular = s(end);
obs.maxSingular = s(1);
obs.rankTolerance = tolRank;
obs.logDetJtJ = 2*sum(log(max(s, realmin)));
end

function Jn = normalizeJacobianColumns(J)
colNorm = sqrt(sum(J.^2,1));
colNorm(colNorm < eps) = 1;
Jn = J ./ colNorm;
end

function ok = isSuccessfulRun(result)
cfg = result.cfg;
post = result.post;
hist = result.history;

ok = post.meanPosErr_mm <= cfg.success.maxMeanPosErr_mm && ...
     post.meanRotErr_deg <= cfg.success.maxMeanRotErr_deg && ...
     post.XTransErr_mm <= cfg.success.maxXTransErr_mm && ...
     post.XRotErr_deg <= cfg.success.maxXRotErr_deg;

if cfg.success.requireFullRank
    ok = ok && hist.finalRank == hist.numParameters;
end
end

function summary = summarizeResult(result)
summary = struct();
summary.seed = result.seed;
summary.success = result.success;
summary.iterations = numel(result.history.cost);
summary.stopReason = result.history.stopReason;
summary.finalCost = result.history.finalCost;
summary.finalRank = result.history.finalRank;
summary.finalCondition = result.history.finalCondition;
summary.finalConditionColumnNormalized = ...
    result.history.finalObservabilityColumnNormalized.condition;
summary.finalMinSingularColumnNormalized = ...
    result.history.finalObservabilityColumnNormalized.minSingular;
summary.finalLogDetJtJColumnNormalized = ...
    result.history.finalObservabilityColumnNormalized.logDetJtJ;
summary.preMeanPosErr_mm = result.pre.meanPosErr_mm;
summary.postMeanPosErr_mm = result.post.meanPosErr_mm;
summary.postMaxPosErr_mm = result.post.maxPosErr_mm;
summary.postMeanRotErr_deg = result.post.meanRotErr_deg;
summary.postMaxRotErr_deg = result.post.maxRotErr_deg;
summary.XTransErr_mm = result.post.XTransErr_mm;
summary.XRotErr_deg = result.post.XRotErr_deg;
summary.YTransErr_mm = result.post.YTransErr_mm;
summary.YRotErr_deg = result.post.YRotErr_deg;
summary.meanAxisDirErr_deg = result.post.meanAxisDirErr_deg;
summary.maxAxisDirErr_deg = result.post.maxAxisDirErr_deg;
summary.meanAxisPointErr_mm = result.post.meanAxisPointErr_mm;
summary.maxAxisPointErr_mm = result.post.maxAxisPointErr_mm;
summary.maxAbsWNormMinusOne = result.post.maxAbsWNormMinusOne;
summary.maxAbsWDotV = result.post.maxAbsWDotV;
summary.jacobianRelErr = result.jacobianCheck.relErr;
summary.jacobianMaxColErr = result.jacobianCheck.maxColErr;
end

function plotCaseResult(result)
history = result.history;
pre = result.pre;
post = result.post;

figure('Color','w');
semilogy(0:numel(history.cost)-1, history.cost, 'o-', 'LineWidth', 1.2);
xlabel('Iteration');
ylabel('Weighted objective');
title('Calibration convergence');
grid on;

figure('Color','w');
plot(pre.posErr_mm, 'o-'); hold on;
plot(post.posErr_mm, 's-');
xlabel('Validation sample');
ylabel('Position error (mm)');
legend('Before calibration','After calibration','Location','best');
title('Validation position error');
grid on;

figure('Color','w');
plot(pre.rotErr_deg, 'o-'); hold on;
plot(post.rotErr_deg, 's-');
xlabel('Validation sample');
ylabel('Rotation error (deg)');
legend('Before calibration','After calibration','Location','best');
title('Validation orientation error');
grid on;
end

function T = ExpSE3_vw(xi)
xi = xi(:);
rho = xi(1:3);
phi = xi(4:6);
theta = norm(phi);
W = hat3(phi);

if theta < 1e-10
    R = eye(3) + W + 0.5*W*W;
    V = eye(3) + 0.5*W + (1/6)*W*W;
else
    R = eye(3) + sin(theta)/theta*W + ...
        (1-cos(theta))/theta^2*(W*W);
    V = eye(3) + (1-cos(theta))/theta^2*W + ...
        (theta-sin(theta))/theta^3*(W*W);
end

T = eye(4);
T(1:3,1:3) = R;
T(1:3,4) = V*rho;
end

function xi = LogSE3_vw(T)
R = T(1:3,1:3);
p = T(1:3,4);

c = (trace(R)-1)/2;
c = min(1,max(-1,c));
theta = acos(c);

if theta < 1e-9
    phi = [R(3,2)-R(2,3); R(1,3)-R(3,1); R(2,1)-R(1,2)]/2;
    W = hat3(phi);
    Vinv = eye(3) - 0.5*W + (1/12)*W*W;
elseif abs(pi-theta) < 1e-6
    L = real(logm(T));
    phi = [L(3,2); L(1,3); L(2,1)];
    rho = L(1:3,4);
    xi = [rho;phi];
    return;
else
    W = theta/(2*sin(theta))*(R-R');
    phi = [W(3,2);W(1,3);W(2,1)];
    Vinv = eye(3) - 0.5*W + ...
        (1/theta^2 - (1+cos(theta))/(2*theta*sin(theta)))*(W*W);
end

rho = Vinv*p;
xi = [rho;phi];
end

function J = LeftJacobianSE3_vw(xi)
A = adSE3_vw(xi);
Z = zeros(6,6);
E = expm([A, eye(6); Z, Z]);
J = E(1:6,7:12);
end

function Ad = Adjoint_vw(T)
R = T(1:3,1:3);
p = T(1:3,4);
Ad = [R, hat3(p)*R; zeros(3), R];
end

function adx = adSE3_vw(xi)
xi = xi(:);
v = xi(1:3);
w = xi(4:6);
adx = [hat3(w), hat3(v); zeros(3), hat3(w)];
end

function R = ExpSO3(phi)
phi = phi(:);
theta = norm(phi);
W = hat3(phi);
if theta < 1e-10
    R = eye(3)+W+0.5*W*W;
else
    R = eye(3)+sin(theta)/theta*W+(1-cos(theta))/theta^2*(W*W);
end
end

function W = hat3(a)
a = a(:);
W = [0,-a(3),a(2); a(3),0,-a(1); -a(2),a(1),0];
end

function a = rotationAngleDeg(R)
c = (trace(R)-1)/2;
c = min(1,max(-1,c));
a = acos(c)*180/pi;
end

function y = ternary(cond,a,b)
if cond
    y = a;
else
    y = b;
end
end

function out = mergeStruct(defaults, overrides)
out = defaults;
names = fieldnames(overrides);
for i = 1:numel(names)
    name = names{i};
    if isfield(out, name) && isstruct(out.(name)) && isstruct(overrides.(name))
        out.(name) = mergeStruct(out.(name), overrides.(name));
    else
        out.(name) = overrides.(name);
    end
end
end
