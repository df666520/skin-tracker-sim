function result = runHTMFullComparisonCase(problem, htmCfg)
%RUNHTMFULLCOMPARISONCASE HTM simultaneous calibration on common KR300 data.
%
% The input problem must be generated once by runJointHandeyeCase(). HTM
% therefore uses the same qCal/Bcal_meas/qVal/Bval_true as proposed and Pan.

cfg = makeHTMCaseConfig(problem.cfg, htmCfg);

if cfg.verbose
    fprintf('\n--- HTM simultaneous X/Y/kinematic comparison method ---\n');
end

tTotal = tic;
htmModel = convertNominalPoEToExtendedDH(problem.xi_nom, problem.M_fixed);
Q0 = htmModel.Q0;

if cfg.htm.checkFKConversion
    fkConvErr = checkPoEHTMForwardKinematics( ...
        problem.qCal, problem.xi_nom, problem.M_fixed, ...
        Q0, htmModel, cfg.htm.numFKCheckSamples);
    if cfg.verbose
        fprintf('Max PoE/HTM nominal FK Frobenius error : %.3e\n', fkConvErr);
    end
    if fkConvErr > cfg.htm.fkConversionTolerance
        error('PoE->HTM conversion failed. FK error %.3e exceeds tolerance %.3e.', ...
            fkConvErr, cfg.htm.fkConversionTolerance);
    end
else
    fkConvErr = NaN;
end

Y0 = makeHTMInitialY(problem.Y_used, cfg);

if cfg.checkJacobian
    [jacRelErr, jacMaxColErr] = checkHTMAnalyticalJacobian( ...
        problem.qCal(1,:), Q0, problem.X_initial, htmModel, ...
        Y0, cfg.jacobianCheckColumns);
    if cfg.verbose
        fprintf('HTM analytical Jacobian relative error : %.3e\n', jacRelErr);
        fprintf('HTM analytical Jacobian max col error : %.3e\n', jacMaxColErr);
    end
else
    jacRelErr = NaN;
    jacMaxColErr = NaN;
end

pre = evaluateHTMCalibration( ...
    problem.qVal, problem.Bval_true, Q0, problem.X_initial, ...
    htmModel, Y0, problem.X_true, problem.Y_true);

[Q_est, X_est, Y_est, history] = solveHTMSimultaneous( ...
    problem.qCal, problem.Bcal_meas, Q0, problem.X_initial, Y0, ...
    htmModel, cfg);

post = evaluateHTMCalibration( ...
    problem.qVal, problem.Bval_true, Q_est, X_est, htmModel, ...
    Y_est, problem.X_true, problem.Y_true);

runtime = toc(tTotal);

info = history;
info.iterations = numel(history.cost);
info.finalRank = history.finalActiveRank;
info.activeDim = numel(history.activeColumns);
info.finalCondition = history.finalActiveCondition;
info.fkConversionError = fkConvErr;
info.jacobianRelErr = jacRelErr;
info.jacobianMaxColErr = jacMaxColErr;

if ~cfg.htm.keepFinalJacobian
    dropFields = {'finalJ','finalActiveJ'};
    for i = 1:numel(dropFields)
        if isfield(info, dropFields{i})
            info = rmfield(info, dropFields{i});
        end
    end
end

result.method = "htm_full";
result.label = "HTM X/Y/Kin";
result.Q_initial = Q0;
result.Q_est = Q_est;
result.X_est = X_est;
result.Y_initial = Y0;
result.Y_est = Y_est;
result.htmModel = htmModel;
result.pre = pre;
result.eval = post;
result.info = info;
result.success = isfinite(post.meanPosErr_mm);
result.runtime_sec = runtime;

if cfg.verbose
    fprintf('HTM validation mean position error : %.9f mm\n', post.meanPosErr_mm);
    fprintf('HTM validation mean rotation error : %.9f deg\n', post.meanRotErr_deg);
    fprintf('HTM hand-eye translation error     : %.9f mm\n', post.XTransErr_mm);
    fprintf('HTM hand-eye rotation error        : %.9f deg\n', post.XRotErr_deg);
    fprintf('HTM Y translation error           : %.9f mm\n', post.YTransErr_mm);
    fprintf('HTM Y rotation error              : %.9f deg\n', post.YRotErr_deg);
    fprintf('HTM active rank / dimension        : %d / %d\n', ...
        history.finalActiveRank, numel(history.activeColumns));
end
end

function cfg = makeHTMCaseConfig(baseCfg, htmCfg)
cfg = baseCfg;
cfg.verbose = getFieldOrDefault(htmCfg, 'verbose', true);
cfg.checkJacobian = getFieldOrDefault(htmCfg, 'checkJacobian', false);
cfg.jacobianCheckColumns = getFieldOrDefault(htmCfg, 'jacobianCheckColumns', 42);
cfg.htm.checkFKConversion = getFieldOrDefault(htmCfg, 'checkFKConversion', true);
cfg.htm.numFKCheckSamples = getFieldOrDefault(htmCfg, 'numFKCheckSamples', 10);
cfg.htm.fkConversionTolerance = getFieldOrDefault(htmCfg, 'fkConversionTolerance', 1e-7);
cfg.htm.identifiabilityMode = getFieldOrDefault(htmCfg, 'identifiabilityMode', 'keep_x_all');
cfg.htm.rankToleranceFactor = getFieldOrDefault(htmCfg, 'rankToleranceFactor', 1.0);
cfg.htm.rotationProjection = getFieldOrDefault(htmCfg, 'rotationProjection', 'svd');
cfg.htm.printActiveParameters = getFieldOrDefault(htmCfg, 'printActiveParameters', true);
cfg.htm.keepFinalJacobian = getFieldOrDefault(htmCfg, 'keepFinalJacobian', false);
% Y is optimized by the HTM baseline.  The initial Y perturbation defaults
% to the same small setup-error scale already defined in the common problem.
cfg.htm.initialYTranslation_mm = getFieldOrDefault(htmCfg, 'initialYTranslation_mm', ...
    baseCfg.yError.translation_mm);
cfg.htm.initialYRotation_deg = getFieldOrDefault(htmCfg, 'initialYRotation_deg', ...
    baseCfg.yError.rotation_deg);
end

function value = getFieldOrDefault(s, name, defaultValue)
if isstruct(s) && isfield(s, name) && ~isempty(s.(name))
    value = s.(name);
else
    value = defaultValue;
end
end

function Y0 = makeHTMInitialY(Yreference, cfg)
dy0 = [cfg.htm.initialYTranslation_mm(:); ...
       cfg.htm.initialYRotation_deg(:)*pi/180];
Y0 = ExpSE3_vw(dy0) * Yreference;
end

%% ----------------------- PoE -> extended HTM ----------------------------
function errMax = checkPoEHTMForwardKinematics(q, xi_nom, M, Q0, htm, numCheck)
N = min(size(q,1), numCheck);
errMax = 0;
for i = 1:N
    A_poe = forwardKinematicsPoE(q(i,:), xi_nom, M);
    A_htm = forwardKinematicsHTM(q(i,:), Q0, htm);
    errMax = max(errMax, norm(A_poe-A_htm, 'fro'));
end
end

function A = forwardKinematicsPoE(qi, xi, M)
A = eye(4);
for k = 1:size(xi,2)
    A = A * ExpSE3_vw(xi(:,k)*qi(k));
end
A = A * M;
end

function A = forwardKinematicsHTM(qi, Q, htm)
A = htm.Hbase;
for k = 1:size(Q,1)
    qrow = Q(k,:);
    qrow(3) = qrow(3) + qi(k);
    A = A * extendedDHTransform(qrow);
end
A = A * htm.Htool;
end

%% ------------------------- HTM calibration ------------------------------
function [Q_est, X_est, Y_est, history] = solveHTMSimultaneous(q, Bmeas, Q0, X0, Y0, htm, cfg)
Q = Q0;
X = X0;
Y = Y0;
lambda = cfg.initialLambda;
W6 = diag([ones(1,3)/cfg.characteristicLength, ones(1,3)]);

[r0,J0] = buildGlobalHTMSystem(q, Bmeas, Q, X, htm, Y, W6);
[activeCols,selection] = selectIdentifiableHTMParameters( ...
    J0, cfg.htm.identifiabilityMode, cfg.htm.rankToleranceFactor);

history.activeColumns = activeCols;
history.inactiveColumns = setdiff(1:size(J0,2), activeCols);
history.parameterLabels = htmParameterLabels();
history.initialResidual = r0;
history.initialFullSingularValues = svd(J0,'econ');
history.initialFullRank = numericalRankFromSVD( ...
    history.initialFullSingularValues, size(J0), cfg.htm.rankToleranceFactor);
history.selection = selection;

if cfg.verbose && cfg.htm.printActiveParameters
    fprintf('--- HTM identifiable-parameter selection ---\n');
    fprintf('Full Jacobian rank: %d / %d\n', history.initialFullRank, size(J0,2));
    fprintf('Active columns     : %d\n', numel(activeCols));
    fprintf('Active parameters  :\n');
    disp(strjoin(history.parameterLabels(activeCols), ', '));
    fprintf('Fixed/redundant parameters:\n');
    if isempty(history.inactiveColumns)
        fprintf('  none\n\n');
    else
        disp(strjoin(history.parameterLabels(history.inactiveColumns), ', '));
        fprintf('\n');
    end
end

history.cost = [];
history.stepNorm = [];
history.lambda = [];
history.activeRank = [];
history.activeCondition = [];
history.fullRank = [];
history.stopReason = "max_iterations";

if cfg.verbose
    fprintf('--- Adaptive LM HTM joint optimization ---\n');
end

for iter = 1:cfg.maxIterations
    [r,Jfull] = buildGlobalHTMSystem(q, Bmeas, Q, X, htm, Y, W6);
    J = Jfull(:,activeCols);
    cost = 0.5*(r'*r);

    sActive = svd(J,'econ');
    rankActive = numericalRankFromSVD(sActive, size(J), cfg.htm.rankToleranceFactor);
    condActive = sActive(1)/max(sActive(end), eps);
    sFull = svd(Jfull,'econ');
    rankFull = numericalRankFromSVD(sFull, size(Jfull), cfg.htm.rankToleranceFactor);

    H = J'*J;
    g = J'*r;
    D = diag(max(diag(H), 1e-12));

    accepted = false;
    deltaActive = zeros(numel(activeCols),1);
    deltaFull = zeros(size(Jfull,2),1);
    candidateCost = cost;

    for trial = 1:cfg.maxLMTrials
        deltaActive = (H + lambda*D) \ g;
        deltaFull(:) = 0;
        deltaFull(activeCols) = deltaActive;

        [Qcand,Xcand,Ycand] = applyHTMIncrement(Q, X, Y, deltaFull, cfg.htm.rotationProjection);
        rcand = buildGlobalHTMResidual(q, Bmeas, Qcand, Xcand, htm, Ycand, W6);
        candidateCost = 0.5*(rcand'*rcand);

        if candidateCost < cost
            Q = Qcand;
            X = Xcand;
            Y = Ycand;
            lambda = max(lambda/3, 1e-12);
            accepted = true;
            break;
        else
            lambda = min(lambda*10, 1e12);
        end
    end

    history.cost(end+1,1) = cost;
    history.stepNorm(end+1,1) = norm(deltaActive);
    history.lambda(end+1,1) = lambda;
    history.activeRank(end+1,1) = rankActive;
    history.activeCondition(end+1,1) = condActive;
    history.fullRank(end+1,1) = rankFull;

    if cfg.verbose
        fprintf(['HTM Iter %2d | cost %.3e -> %.3e | ||d_active|| %.3e | ', ...
                 'lambda %.3e | rank %d/%d | %s\n'], ...
            iter, cost, candidateCost, norm(deltaActive), lambda, ...
            rankActive, numel(activeCols), ternaryLocal(accepted,'accepted','rejected'));
    end

    if ~accepted
        history.stopReason = "no_descending_step";
        break;
    end

    if norm(deltaActive) < cfg.stepTolerance
        history.stopReason = "step_tolerance";
        if cfg.verbose
            fprintf('HTM stop: active parameter increment is below tolerance.\n');
        end
        break;
    end

    if abs(cost-candidateCost)/max(cost,eps) < cfg.costTolerance
        history.stopReason = "cost_tolerance";
        if cfg.verbose
            fprintf('HTM stop: relative objective decrease is below tolerance.\n');
        end
        break;
    end
end

[rFinal,JFinal] = buildGlobalHTMSystem(q, Bmeas, Q, X, htm, Y, W6);
JFinalActive = JFinal(:,activeCols);
sA = svd(JFinalActive,'econ');
sF = svd(JFinal,'econ');

history.finalResidual = rFinal;
history.finalCost = 0.5*(rFinal'*rFinal);
history.finalJ = JFinal;
history.finalActiveJ = JFinalActive;
history.finalActiveSingularValues = sA;
history.finalFullSingularValues = sF;
history.finalActiveRank = numericalRankFromSVD( ...
    sA, size(JFinalActive), cfg.htm.rankToleranceFactor);
history.finalFullRank = numericalRankFromSVD( ...
    sF, size(JFinal), cfg.htm.rankToleranceFactor);
history.finalActiveCondition = sA(1)/max(sA(end), eps);

Q_est = Q;
X_est = X;
Y_est = Y;
end

function [activeCols,info] = selectIdentifiableHTMParameters(J, mode, tolFactor)
nKin = 30;
xCols = 31:36;
yCols = 37:42;
xyCols = [xCols,yCols];

switch lower(mode)
    case 'keep_x_all'
        % Disable pivoted-QR selection. Optimize every extended-DH and
        % hand-eye X parameter, while keeping robot-world Y fixed.
        % Rank deficiency is diagnosed but does not trigger column removal.
        activeCols = [1:nKin, xCols];
        info.rankX = NaN;
        info.rankKinBeyondX = NaN;
        info.rankXY = NaN;
        info.rankKinBeyondXY = NaN;

    case 'keep_xy_qr'
        % Keep all X and Y coordinates, and select only kinematic columns
        % that add information beyond the coordinate-parameter subspace.
        Jxy = J(:,xyCols);
        [Uxy,Sxy,~] = svd(Jxy,'econ');
        sxy = diag(Sxy);
        rankXY = numericalRankFromSVD(sxy, size(Jxy), tolFactor);
        if rankXY > 0
            Qxy = Uxy(:,1:rankXY);
            JkOrth = J(:,1:nKin) - Qxy*(Qxy'*J(:,1:nKin));
        else
            JkOrth = J(:,1:nKin);
        end

        [~,R,p] = qr(JkOrth,0);
        p = p(:)';
        d = abs(diag(R));
        if isempty(d)
            rankKin = 0;
        else
            tol = tolFactor*max(size(JkOrth))*eps(max(d));
            rankKin = sum(d > tol);
        end

        kinActive = sort(p(1:rankKin));
        activeCols = [kinActive, xyCols];

        s = svd(J(:,activeCols),'econ');
        r = numericalRankFromSVD(s, size(J(:,activeCols)), tolFactor);
        if r < numel(activeCols)
            error('keep_xy_qr produced a dependent active set (%d/%d).', ...
                r, numel(activeCols));
        end

        info.rankXY = rankXY;
        info.rankKinBeyondXY = rankKin;
        info.rankX = NaN;
        info.rankKinBeyondX = NaN;

    case 'keep_x_qr'
        Jx = J(:,xCols);
        [Ux,Sx,~] = svd(Jx,'econ');
        sx = diag(Sx);
        rankX = numericalRankFromSVD(sx, size(Jx), tolFactor);
        if rankX > 0
            Qx = Ux(:,1:rankX);
            JkOrth = J(:,1:nKin) - Qx*(Qx'*J(:,1:nKin));
        else
            JkOrth = J(:,1:nKin);
        end

        [~,R,p] = qr(JkOrth,0);
        p = p(:)';
        d = abs(diag(R));
        if isempty(d)
            rankKin = 0;
        else
            tol = tolFactor*max(size(JkOrth))*eps(max(d));
            rankKin = sum(d > tol);
        end

        kinActive = sort(p(1:rankKin));
        activeCols = [kinActive, xCols];

        s = svd(J(:,activeCols),'econ');
        r = numericalRankFromSVD(s, size(J(:,activeCols)), tolFactor);
        if r < numel(activeCols)
            error('keep_x_qr produced a dependent active set (%d/%d).', ...
                r, numel(activeCols));
        end

        info.rankX = rankX;
        info.rankKinBeyondX = rankKin;

    case 'qr_all'
        [~,R,p] = qr(J,0);
        p = p(:)';
        d = abs(diag(R));
        if isempty(d)
            r = 0;
        else
            tol = tolFactor*max(size(J))*eps(max(d));
            r = sum(d > tol);
        end
        activeCols = sort(p(1:r));
        info.rankX = NaN;
        info.rankKinBeyondX = NaN;

    otherwise
        error('Unknown cfg.htm.identifiabilityMode: %s', mode);
end

info.mode = mode;
info.activeColumns = activeCols;
end

function rankJ = numericalRankFromSVD(s, sz, tolFactor)
if isempty(s)
    rankJ = 0;
    return;
end
tol = tolFactor*max(sz)*eps(max(s));
rankJ = sum(s > tol);
end

function [r,J] = buildGlobalHTMSystem(q, Bmeas, Q, X, htm, Y, W6)
N = size(q,1);
r = zeros(6*N,1);
J = zeros(6*N,42);

for i = 1:N
    [Bpred,Ji] = buildOneHTMSample(q(i,:), Q, X, htm, Y);
    Ei = rightDivideMatrix(Bmeas(:,:,i), Bpred) - eye(4);
    ri = T2D_HTM(Ei);

    rows = 6*i-5:6*i;
    r(rows) = W6 * ri;
    J(rows,:) = W6 * Ji;
end
end

function r = buildGlobalHTMResidual(q, Bmeas, Q, X, htm, Y, W6)
N = size(q,1);
r = zeros(6*N,1);
for i = 1:N
    Bpred = predictHTMSample(q(i,:), Q, X, htm, Y);
    Ei = rightDivideMatrix(Bmeas(:,:,i), Bpred) - eye(4);
    r(6*i-5:6*i) = W6 * T2D_HTM(Ei);
end
end

function [Bpred,J] = buildOneHTMSample(qi, Q, X, htm, Y)
n = size(Q,1);
T = cell(n,1);
dT = cell(n,5);

for k = 1:n
    qrow = Q(k,:);
    qrow(3) = qrow(3) + qi(k);
    [T{k},dTa,dTalpha,dTtheta,dTd,dTbeta] = ...
        extendedDHTransformAndPartials(qrow);
    dT{k,1} = dTa;
    dT{k,2} = dTalpha;
    dT{k,3} = dTd;
    dT{k,4} = dTtheta;
    dT{k,5} = dTbeta;
end

prefix = cell(n+1,1);
suffix = cell(n+1,1);
prefix{1} = htm.Hbase;
for k = 1:n
    prefix{k+1} = prefix{k} * T{k};
end
suffix{n+1} = htm.Htool;
for k = n:-1:1
    suffix{k} = T{k} * suffix{k+1};
end

A = prefix{n+1} * htm.Htool;
Bpred = Y \ (A * X);

J = zeros(6,5*n+12);

for k = 1:n
    cols = [k, n+k, 2*n+k, 3*n+k, 4*n+k];
    for pidx = 1:5
        dA = prefix{k} * dT{k,pidx} * suffix{k+1};
        dB = Y \ (dA * X);
        C = rightDivideMatrix(dB, Bpred);
        J(:,cols(pidx)) = T2D_HTM(C);
    end
end

for j = 1:6
    e = zeros(6,1);
    e(j) = 1;
    dX = X * D2T_HTM(e);
    dB = Y \ (A * dX);
    C = rightDivideMatrix(dB, Bpred);
    J(:,5*n+j) = T2D_HTM(C);
end

% Y is updated by a left perturbation, Y^+ = Exp(dy^)Y.  For
% B = Y^{-1}AX, the corresponding left-trivialized pose sensitivity is
% dB*B^{-1} = -Ad_{Y^{-1}} dy.
J(:,5*n+7:5*n+12) = jacobianYLeftPerturbationHTM(Y);
end

function B = predictHTMSample(qi, Q, X, htm, Y)
A = forwardKinematicsHTM(qi, Q, htm);
B = Y \ (A * X);
end

function [Qnew,Xnew,Ynew] = applyHTMIncrement(Q, X, Y, delta, rotationProjection)
n = size(Q,1);
if numel(delta) ~= 5*n+12
    error('Unexpected HTM increment dimension: %d', numel(delta));
end

Qnew = Q;
Qnew(:,2) = Qnew(:,2) + delta(1:n);
Qnew(:,1) = Qnew(:,1) + delta(n+1:2*n);
Qnew(:,4) = Qnew(:,4) + delta(2*n+1:3*n);
Qnew(:,3) = Qnew(:,3) + delta(3*n+1:4*n);
Qnew(:,5) = Qnew(:,5) + delta(4*n+1:5*n);

dx = delta(5*n+1:5*n+6);
dy = delta(5*n+7:5*n+12);
Xnew = X + X * D2T_HTM(dx);
Xnew(4,:) = [0 0 0 1];

switch lower(rotationProjection)
    case 'svd'
        Xnew(1:3,1:3) = projectSO3(Xnew(1:3,1:3));
    otherwise
        error('Unsupported rotation projection: %s', rotationProjection);
end

% Exact SE(3) left update for the robot-to-measurement transform.
Ynew = ExpSE3_vw(dy) * Y;
end

function Jy = jacobianYLeftPerturbationHTM(Y)
T = Y \ eye(4);
R = T(1:3,1:3);
p = T(1:3,4);
Jy = -[R, hat3(p)*R; zeros(3), R];
end

%% ------------------------ HTM differential model ------------------------
function [T,dTa,dTalpha,dTtheta,dTd,dTbeta] = extendedDHTransformAndPartials(qr)
alpha = qr(1);
a = qr(2);
theta = qr(3);
d = qr(4);
beta = qr(5);

ca = cos(alpha); sa = sin(alpha);
cb = cos(beta);  sb = sin(beta);
ct = cos(theta); st = sin(theta);

T = [ ...
    cb*ct,          -cb*st,          sb,      a+d*sb; ...
    ca*st+ct*sa*sb, ca*ct-sa*sb*st, -cb*sa, -cb*d*sa; ...
    sa*st-ca*ct*sb, ct*sa+ca*sb*st, ca*cb,  ca*cb*d; ...
    0,              0,               0,       1];

dTa = zeros(4);
dTa(1,4) = 1;

dTalpha = [ ...
    0,0,0,0; ...
    -sa*st+ct*ca*sb, -sa*ct-ca*sb*st, -cb*ca, -cb*d*ca; ...
     ca*st+sa*ct*sb,  ct*ca-sa*sb*st, -sa*cb, -sa*cb*d; ...
    0,0,0,0];

dTtheta = [ ...
    -cb*st, -cb*ct, 0,0; ...
     ca*ct-st*sa*sb, -ca*st-sa*sb*ct, 0,0; ...
     sa*ct+ca*st*sb, -st*sa+ca*sb*ct, 0,0; ...
     0,0,0,0];

dTd = zeros(4);
dTd(1:3,4) = [sb; -cb*sa; ca*cb];

dTbeta = [ ...
    -sb*ct,      sb*st,     cb,      d*cb; ...
     ct*sa*cb, -sa*cb*st,  sb*sa,   sb*d*sa; ...
    -ca*ct*cb,  ca*cb*st, -ca*sb,  -ca*sb*d; ...
     0,0,0,0];
end

function T = extendedDHTransform(qr)
[T,~,~,~,~,~] = extendedDHTransformAndPartials(qr);
end

function d = T2D_HTM(T)
d = zeros(6,1);
d(1:3) = T(1:3,4);
d(4) = (T(3,2)-T(2,3))/2;
d(5) = (T(1,3)-T(3,1))/2;
d(6) = (T(2,1)-T(1,2))/2;
end

function T = D2T_HTM(d)
T = zeros(4);
T(1:3,1:3) = hat3(d(4:6));
T(1:3,4) = d(1:3);
end

%% ------------------------- Jacobian verification ------------------------
function [relErr,maxColErr] = checkHTMAnalyticalJacobian(qi, Q, X, htm, Y, maxCols)
[B0,Jana] = buildOneHTMSample(qi, Q, X, htm, Y);
nCols = min(size(Jana,2), maxCols);
Jnum = zeros(6,nCols);
colErr = zeros(nCols,1);
n = size(Q,1);

for j = 1:nCols
    Qp = Q;
    Xp = X;
    Yp = Y;

    if j <= 5*n
        if j <= n
            k = j; field = 2; h = 1e-5;
        elseif j <= 2*n
            k = j-n; field = 1; h = 1e-8;
        elseif j <= 3*n
            k = j-2*n; field = 4; h = 1e-5;
        elseif j <= 4*n
            k = j-3*n; field = 3; h = 1e-8;
        else
            k = j-4*n; field = 5; h = 1e-8;
        end
        Qp(k,field) = Qp(k,field) + h;
    elseif j <= 5*n+6
        c = j - 5*n;
        if c <= 3
            h = 1e-5;
        else
            h = 1e-8;
        end
        e = zeros(6,1);
        e(c) = h;
        Xp = X + X * D2T_HTM(e);
    else
        c = j - (5*n+6);
        if c <= 3
            h = 1e-5;
        else
            h = 1e-8;
        end
        e = zeros(6,1);
        e(c) = h;
        Yp = ExpSE3_vw(e) * Y;
    end

    Bp = predictHTMSample(qi, Qp, Xp, htm, Yp);
    Jnum(:,j) = T2D_HTM(rightDivideMatrix(Bp, B0) - eye(4)) / h;
    colErr(j) = norm(Jnum(:,j)-Jana(:,j)) / max(norm(Jana(:,j)), 1e-12);
end

relErr = norm(Jnum-Jana(:,1:nCols),'fro') / ...
    max(norm(Jana(:,1:nCols),'fro'), 1e-12);
maxColErr = max(colErr);
end

%% ------------------------------ Evaluation ------------------------------
function out = evaluateHTMCalibration(q, Btrue, Qest, Xest, htm, Yused, Xtrue, Ytrue)
N = size(q,1);
Bpred = zeros(4,4,N);
posErr = zeros(N,1);
rotErr = zeros(N,1);

for i = 1:N
    Bpred(:,:,i) = predictHTMSample(q(i,:), Qest, Xest, htm, Yused);
    Terr = rightDivideMatrix(Btrue(:,:,i), Bpred(:,:,i));
    posErr(i) = norm(Terr(1:3,4));
    rotErr(i) = rotationAngleDeg(Terr(1:3,1:3));
end

TXerr = Xtrue \ Xest;
TYerr = Ytrue \ Yused;

out.XTransErr_mm = norm(TXerr(1:3,4));
out.XRotErr_deg = rotationAngleDeg(TXerr(1:3,1:3));
out.YTransErr_mm = norm(TYerr(1:3,4));
out.YRotErr_deg = rotationAngleDeg(TYerr(1:3,1:3));
out.Bpred = Bpred;
out.posErr_mm = posErr;
out.rotErr_deg = rotErr;
out.meanPosErr_mm = mean(posErr);
out.maxPosErr_mm = max(posErr);
out.meanRotErr_deg = mean(rotErr);
out.maxRotErr_deg = max(rotErr);
end

function labels = htmParameterLabels()
labels = cell(1,42);
idx = 1;
groups = {'da','dalpha','dd','dtheta','dbeta'};
for g = 1:numel(groups)
    for k = 1:6
        labels{idx} = sprintf('%s%d', groups{g}, k);
        idx = idx + 1;
    end
end
xNames = {'dX_tx','dX_ty','dX_tz','dX_rx','dX_ry','dX_rz'};
for k = 1:6
    labels{30+k} = xNames{k};
end
yNames = {'dY_tx','dY_ty','dY_tz','dY_rx','dY_ry','dY_rz'};
for k = 1:6
    labels{36+k} = yNames{k};
end
end

%% ---------------------------- SE(3) utilities ---------------------------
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
T(1:3,4) = V * rho;
end

function W = hat3(a)
a = a(:);
W = [0,-a(3),a(2); a(3),0,-a(1); -a(2),a(1),0];
end

function R = projectSO3(A)
[U,~,V] = svd(A);
R = U * diag([1,1,det(U*V')]) * V';
end

function a = rotationAngleDeg(R)
c = (trace(R)-1)/2;
c = min(1, max(-1, c));
a = acos(c)*180/pi;
end

function C = rightDivideMatrix(A, B)
% Equivalent to A/B, implemented as a linear solve to avoid explicit inverse.
C = (B' \ A')';
end

function y = ternaryLocal(cond, a, b)
if cond
    y = a;
else
    y = b;
end
end
