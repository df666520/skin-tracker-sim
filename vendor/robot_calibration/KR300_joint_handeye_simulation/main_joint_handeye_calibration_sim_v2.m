%% Joint kinematic + hand-eye calibration simulation for KUKA KR300
% -------------------------------------------------------------------------
% Purpose
%   Verify the calibration model
%
%       B_i = Y^{-1} G_1(q_1) ... G_6(q_6) M X
%
%   under the assumptions:
%       1) Y is independently established and held fixed;
%       2) M = exp(xi_st^) is a user-defined terminal reference and held fixed;
%       3) the six joint twists xi_k and hand-eye transform X are jointly
%          estimated in one Gauss-Newton / Levenberg-Marquardt system.
%
% Parameter convention used throughout this file
%   xi = [v; w] in R^6, where
%       v : translational part, in mm for joint twists / exponential coords
%       w : rotational part, in rad for exponential coordinates
%
% Differential convention
%   [delta B_i * B_i^{-1}]^vee = J_i * delta_theta
%
% with
%   J_x,i = Ad(Y^{-1} G_1...G_6 M) * J_l(xi_x)
%   J_xik,i = Ad(Y^{-1} G_1...G_{k-1}) * J(xi_k,q_ki)
%   J(xi_k,q) = q * J_l(q xi_k)
%
% No external robotics toolbox is required. All SE(3) utilities are included
% as local functions at the end of this file.
% -------------------------------------------------------------------------

clear; clc; close all;
rng(42);

%% 1. Configuration
cfg.numCalibrationSamples = 80;
cfg.numValidationSamples  = 40;
cfg.maxIterations         = 50;
cfg.stepTolerance         = 1e-10;
cfg.costTolerance         = 1e-12;
cfg.initialLambda         = 1e-3;
cfg.maxLMTrials           = 12;
cfg.characteristicLength  = 1000.0; % mm; balances translation and rotation
cfg.checkJacobian          = true;
cfg.jacobianCheckColumns  = 42;     % 6*6 joint params + 6 hand-eye params
cfg.saveResults            = true;

% Simulated geometric errors of the robot joint axes.
cfg.axisPointStd_mm        = 1.5/10;
cfg.axisDirectionStd_deg   = 0.08/10;

% Initial hand-eye error relative to the true X.
cfg.initialXTranslation_mm = [8; -6; 5]/10;
cfg.initialXRotation_deg   = [0.40; -0.30; 0.50]/10;

% Measurement noise. First run noise-free to verify the formulation.
cfg.noise.enable           = false; % false
cfg.noise.sigmaTrans_mm    = 0.02;
cfg.noise.sigmaRot_deg     = 0.002;

% Optional error in the independently established Y used by the solver.
% Keep disabled for the basic identifiability / algorithm verification.
cfg.yError.enable          = false;
cfg.yError.translation_mm  = [0.10; -0.10; 0.10];
cfg.yError.rotation_deg    = [0.005; -0.005; 0.005];

% Controller-angle sampling ranges [deg]. These are deliberately broad but
% avoid repeatedly sampling close to +/- 2*pi, where exponential-coordinate
% Jacobians can become poorly conditioned.
% cfg.sampleRangeDeg = [ ...
%     -150,  150; ... % A1
%     -120,  -10; ... % A2
%     -100,  140; ... % A3
%     -180,  180; ... % A4
%      -95,   95; ... % A5
%     -180,  180];    % A6

cfg.sampleRangeDeg = [ ...
    -90,  90; ... % A1
    -120,  -60; ... % A2
    0,  140; ... % A3
    -180,  180; ... % A4
     -95,   95; ... % A5
    -90,  90];    % A6

%% 2. Nominal KR300 model and fixed coordinate transforms
model = makeKR300NominalModel();

xi_nom  = model.xi_nom;   % 6 x 6, columns are [v;w]
p_nom   = model.p_nom;    % 3 x 6
w_nom   = model.w_nom;    % 3 x 6
M_fixed = model.M;        % fixed terminal zero/reference transform
Y_true  = model.Y;        % base <- laser/world transform
X_true  = model.X_true;   % flange/end <- target/sensor transform

% The solver uses the independently established Y. In the basic test this
% equals the ground-truth Y exactly.
Y_used = Y_true;
if cfg.yError.enable
    dy = [cfg.yError.translation_mm; cfg.yError.rotation_deg*pi/180];
    Y_used = ExpSE3_vw(dy) * Y_true;
end

%% 3. Generate the true robot geometry
% Perturb each physical revolute axis by perturbing an axis point and its
% direction, then rebuild xi=[p x w; w]. This guarantees a physically valid
% simulated ground truth while allowing the estimator itself to use the
% 6-parameter twist representation.
[xi_true, p_true, w_true] = perturbJointAxes( ...
    p_nom, w_nom, cfg.axisPointStd_mm, cfg.axisDirectionStd_deg);

%% 4. Generate calibration and validation joint configurations
[qCal, qCalControllerDeg] = sampleKR300JointAngles( ...
    cfg.numCalibrationSamples, cfg.sampleRangeDeg);
[qVal, qValControllerDeg] = sampleKR300JointAngles( ...
    cfg.numValidationSamples, cfg.sampleRangeDeg);

%% 5. Generate simulated external-measurement data
% Ground-truth measurement model:
%   B_i^* = Y_true^{-1} prod_k exp(xi_k^true q_ki) M_fixed X_true
Bcal_true = generateMeasurements(qCal, xi_true, M_fixed, X_true, Y_true);
Bval_true = generateMeasurements(qVal, xi_true, M_fixed, X_true, Y_true);

Bcal_meas = Bcal_true;
if cfg.noise.enable
    Bcal_meas = addPoseNoise(Bcal_true, ...
        cfg.noise.sigmaTrans_mm, cfg.noise.sigmaRot_deg);
end

%% 6. Initial values
xi0 = xi_nom;

deltaX0 = [cfg.initialXTranslation_mm; cfg.initialXRotation_deg*pi/180];
X0 = ExpSE3_vw(deltaX0) * X_true;
xi_x0 = LogSE3_vw(X0);

fprintf('\n============================================================\n');
fprintf('KR300 joint-kinematic + hand-eye calibration simulation\n');
fprintf('Calibration samples : %d\n', cfg.numCalibrationSamples);
fprintf('Validation samples  : %d\n', cfg.numValidationSamples);
fprintf('Unknown dimension   : %d (= 6x6 joint twists + 6 X)\n', 42);
fprintf('Measurement noise   : %s\n', ternary(cfg.noise.enable,'ON','OFF'));
fprintf('Y setup error       : %s\n', ternary(cfg.yError.enable,'ON','OFF'));
fprintf('============================================================\n\n');

%% 7. Verify the analytical Jacobian before optimization
if cfg.checkJacobian
    fprintf('--- Analytical Jacobian verification (sample 1) ---\n');
    [relJacErr, maxColErr] = checkAnalyticalJacobian( ...
        qCal(1,:), xi0, xi_x0, M_fixed, Y_used, cfg.jacobianCheckColumns);
    fprintf('Relative Frobenius error : %.3e\n', relJacErr);
    fprintf('Maximum column rel. error: %.3e\n\n', maxColErr);
end

%% 8. Errors before calibration
X_init = ExpSE3_vw(xi_x0);
pre = evaluateCalibration(qVal, Bval_true, xi0, X_init, ...
    xi_true, X_true, M_fixed, Y_true, Y_used);

fprintf('--- Before calibration ---\n');
fprintf('Validation mean position error : %.6f mm\n', pre.meanPosErr_mm);
fprintf('Validation max  position error : %.6f mm\n', pre.maxPosErr_mm);
fprintf('Validation mean rotation error : %.6f deg\n', pre.meanRotErr_deg);
fprintf('Validation max  rotation error : %.6f deg\n', pre.maxRotErr_deg);
fprintf('Hand-eye translation error     : %.6f mm\n', pre.XTransErr_mm);
fprintf('Hand-eye rotation error        : %.6f deg\n\n', pre.XRotErr_deg);

%% 9. Joint optimization by adaptive Levenberg-Marquardt
[xi_est, xi_x_est, history] = solveJointKinematicHandEye( ...
    qCal, Bcal_meas, xi0, xi_x0, M_fixed, Y_used, cfg);
X_est = ExpSE3_vw(xi_x_est);

%% 10. Post-calibration evaluation on unseen validation configurations
post = evaluateCalibration(qVal, Bval_true, xi_est, X_est, ...
    xi_true, X_true, M_fixed, Y_true, Y_used);

fprintf('\n--- After calibration ---\n');
fprintf('Validation mean position error : %.9f mm\n', post.meanPosErr_mm);
fprintf('Validation max  position error : %.9f mm\n', post.maxPosErr_mm);
fprintf('Validation mean rotation error : %.9f deg\n', post.meanRotErr_deg);
fprintf('Validation max  rotation error : %.9f deg\n', post.maxRotErr_deg);
fprintf('Hand-eye translation error     : %.9f mm\n', post.XTransErr_mm);
fprintf('Hand-eye rotation error        : %.9f deg\n\n', post.XRotErr_deg);

fprintf('--- Joint-axis parameter comparison ---\n');
for k = 1:6
    fprintf(['Joint %d: direction error = %.6e deg, ', ...
             'axis-point error = %.6e mm, twist-vector error = %.6e\n'], ...
        k, post.axisDirErr_deg(k), post.axisPointErr_mm(k), ...
        norm(xi_est(:,k)-xi_true(:,k)));
end

fprintf('\nGlobal stacked Jacobian rank at final estimate: %d / %d\n', ...
    history.finalRank, size(history.finalJ,2));
fprintf('Global stacked Jacobian condition number      : %.3e\n', ...
    history.finalCondition);

%% 11. Plots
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

%% 12. Save reproducible result
if cfg.saveResults
    result.cfg = cfg;
    result.model = model;
    result.xi_true = xi_true;
    result.xi_initial = xi0;
    result.xi_est = xi_est;
    result.X_true = X_true;
    result.X_initial = X_init;
    result.X_est = X_est;
    result.Y_true = Y_true;
    result.Y_used = Y_used;
    result.M_fixed = M_fixed;
    result.qCal = qCal;
    result.qVal = qVal;
    result.qCalControllerDeg = qCalControllerDeg;
    result.qValControllerDeg = qValControllerDeg;
    result.Bcal_true = Bcal_true;
    result.Bcal_meas = Bcal_meas;
    result.Bval_true = Bval_true;
    result.pre = pre;
    result.post = post;
    result.history = history;
    save('joint_handeye_sim_result.mat','result');
end

%% ========================================================================
%% Local functions
%% ========================================================================

function model = makeKR300NominalModel()
    % Nominal joint-axis geometry follows the previous KR300 simulation code.
    % Each column is one joint axis.
    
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
        v = cross(p(:,k),w(:,k));
        xi(:,k) = [v;w(:,k)];
    end
    
    % The following transforms are inherited from the previous KR300 simulation.
    % Y = ^B T_L : laser/world frame expressed in robot-base coordinates.
    Y = [1,0,0,3000; ...
         0,1,0,-2800; ...
         0,0,1,1200; ...
         0,0,0,1];
    
    % True flange/end-to-target (hand-eye) transformation X.
    X_true = [0,0,-1,-200; ...
              0,1, 0,   0; ...
              1,0, 0, 600; ...
              0,0, 0,   1];

    % Fixed terminal reference M = ^B T_E(0)
    M = [0, 0, 1, 1790; ...
         0, 1, 0,   0; ...
        -1, 0, 0, 1910; ...
         0, 0,0,   1]
    
    % Previous composite zero-configuration target pose ^B T_S(0).
    T_BS0 = M * X_true
    
    model.p_nom = p;
    model.w_nom = w;
    model.xi_nom = xi;
    model.Y = Y;
    model.X_true = X_true;
    model.M = M;
    model.T_BS0 = T_BS0;
end

function [xi_true,p_true,w_true] = perturbJointAxes(p_nom,w_nom,sigmaP,sigmaDirDeg)
% Construct physically valid perturbed revolute axes.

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
% Generate controller joint angles, then apply the same PoE offsets used in
% the previous KR300 code: q2 -> q2+90 deg, q3 -> q3-90 deg.

qControllerDeg = zeros(N,6);
for k = 1:6
    lo = rangeDeg(k,1);
    hi = rangeDeg(k,2);
    qControllerDeg(:,k) = lo + (hi-lo)*rand(N,1);
end

qDeg = qControllerDeg;
qDeg(:,2) = qDeg(:,2) + 90;
qDeg(:,3) = qDeg(:,3) - 90;
q = qDeg*pi/180;
end

function B = generateMeasurements(q,xi,M,X,Y)
N = size(q,1);
B = zeros(4,4,N);
Yinv = inv(Y);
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

function [xi_est,xi_x_est,history] = solveJointKinematicHandEye( ...
    q,Bmeas,xi0,xi_x0,M,Y,cfg)

    xi = xi0;
    xi_x = xi_x0;
    lambda = cfg.initialLambda;
    
    W6 = diag([ones(1,3)/cfg.characteristicLength, ones(1,3)]);
    
    history.cost = [];
    history.stepNorm = [];
    history.lambda = [];
    history.rank = [];
    history.condition = [];
    
    fprintf('--- Adaptive LM joint optimization ---\n');
    for iter = 1:cfg.maxIterations
        [r,J] = buildGlobalSystem(q,Bmeas,xi,xi_x,M,Y,W6);
        cost = 0.5*(r'*r);
    
        H = J'*J;
        g = J'*r;
        D = diag(max(diag(H),1e-12));
    
        accepted = false;
        delta = zeros(size(J,2),1);
        candidateCost = cost;
    
        for trial = 1:cfg.maxLMTrials
            delta = (H + lambda*D) \ g;
    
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
    
        s = svd(J,'econ');
        tolRank = max(size(J))*eps(max(s));
        rankJ = sum(s > tolRank);
        condJ = s(1)/max(s(end),eps);
    
        history.cost(end+1,1) = cost;
        history.stepNorm(end+1,1) = norm(delta);
        history.lambda(end+1,1) = lambda;
        history.rank(end+1,1) = rankJ;
        history.condition(end+1,1) = condJ;
    
        fprintf(['Iter %2d | cost %.3e -> %.3e | ||d|| %.3e | ', ...
                 'lambda %.3e | rank %d/%d | %s\n'], ...
            iter, cost, candidateCost, norm(delta), lambda, rankJ, size(J,2), ...
            ternary(accepted,'accepted','rejected'));
    
        if ~accepted
            warning('LM failed to find a descending step. Iteration stopped.');
            break;
        end
    
        if norm(delta) < cfg.stepTolerance
            fprintf('Stop: parameter increment is below tolerance.\n');
            break;
        end
    
        if abs(cost-candidateCost)/max(cost,eps) < cfg.costTolerance
            fprintf('Stop: relative objective decrease is below tolerance.\n');
            break;
        end
end

% Recompute final system for rank/condition reporting.
[rFinal,JFinal] = buildGlobalSystem(q,Bmeas,xi,xi_x,M,Y,W6);
s = svd(JFinal,'econ');
tolRank = max(size(JFinal))*eps(max(s));
history.finalRank = sum(s > tolRank);
history.finalCondition = s(1)/max(s(end),eps);
history.finalJ = JFinal;
history.finalResidual = rFinal;
history.finalCost = 0.5*(rFinal'*rFinal);

xi_est = xi;
xi_x_est = xi_x;
end

function [r,J] = buildGlobalSystem(q,Bmeas,xi,xi_x,M,Y,W6)
N = size(q,1);
n = size(xi,2);
r = zeros(6*N,1);
J = zeros(6*N,6*n+6);

for i = 1:N
    [Bi,Ji] = buildOneSample(q(i,:),xi,xi_x,M,Y);

    % Correction residual: B_meas = Exp(r^) * B_pred locally.
    ri = LogSE3_vw(Bmeas(:,:,i) / Bi);

    rows = 6*i-5:6*i;
    r(rows) = W6*ri;
    J(rows,:) = W6*Ji;
end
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
% Implements the analytical Jacobian derived in the conversation:
%   J_xik = Ad(Y^-1 G1...G_{k-1}) J(xi_k,q_k)
%   J_X   = Ad(Y^-1 G1...Gn M) J_l(xi_x)

n = size(xi,2);
Yinv = inv(Y);
prefix = Yinv;
J = zeros(6,6*n+6);

for k = 1:n
    % Local Lie derivative of G_k=Exp(xi_k q_k):
    % [delta G_k G_k^-1]^vee = q_k J_l(q_k xi_k) delta xi_k.
    Jlocal = qi(k) * LeftJacobianSE3_vw(xi(:,k)*qi(k));
    J(:,6*k-5:6*k) = Adjoint_vw(prefix) * Jlocal;

    Gk = ExpSE3_vw(xi(:,k)*qi(k));
    prefix = prefix * Gk;
end

X = ExpSE3_vw(xi_x);
H = prefix * M; % Y^-1 G1...Gn M
Jx = Adjoint_vw(H) * LeftJacobianSE3_vw(xi_x);
J(:,6*n+1:6*n+6) = Jx;

B = H * X;
end

function B = predictOneSample(qi,xi,xi_x,M,Y)
P = eye(4);
for k = 1:size(xi,2)
    P = P * ExpSE3_vw(xi(:,k)*qi(k));
end
B = inv(Y) * P * M * ExpSE3_vw(xi_x);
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
% v/rho components are in mm; w/phi components are dimensionless/rad.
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

TXerr = XTrue \ XEst; % X_true^{-1} X_est
out.XTransErr_mm = norm(TXerr(1:3,4));
out.XRotErr_deg = rotationAngleDeg(TXerr(1:3,1:3));

out.posErr_mm = posErr;
out.rotErr_deg = rotErr;
out.meanPosErr_mm = mean(posErr);
out.maxPosErr_mm = max(posErr);
out.meanRotErr_deg = mean(rotErr);
out.maxRotErr_deg = max(rotErr);

out.axisDirErr_deg = zeros(6,1);
out.axisPointErr_mm = zeros(6,1);
for k = 1:6
    we = xiEst(4:6,k);
    wt = xiTrue(4:6,k);
    we = we/norm(we);
    wt = wt/norm(wt);
    c = min(1,max(-1,dot(we,wt)));
    out.axisDirErr_deg(k) = acos(c)*180/pi;

    % Closest point of the screw axis to the coordinate origin for
    % v = p x w. This remains a useful diagnostic even if the optimizer
    % temporarily uses an unconstrained 6D twist representation.
    pe = cross(we,xiEst(1:3,k))/(norm(we)^2);
    pt = cross(wt,xiTrue(1:3,k))/(norm(wt)^2);
    out.axisPointErr_mm(k) = norm(pe-pt);
end

% Keep these for diagnosing an intentionally perturbed external Y.
out.YDifference = Ytrue \ Yused;
end

%% --------------------------- SE(3) utilities ----------------------------

function T = ExpSE3_vw(xi)
% Exponential map for xi=[rho;phi] or [v;w]*q, using [v;w] ordering.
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
% Logarithm map returning [rho;phi] in [v;w] ordering.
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
    % Robust fallback near pi.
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
% Left Jacobian defined by
%   [delta Exp(xi^) Exp(-xi^)]^vee = J_l(xi) delta xi.
%
% Rather than using a long closed-form Q block, compute
%   J_l(xi) = integral_0^1 exp(s ad_xi) ds
% exactly (to numerical precision) through one 12x12 matrix exponential.
A = adSE3_vw(xi);
Z = zeros(6,6);
E = expm([A, eye(6); Z, Z]);
J = E(1:6,7:12);
end

function Ad = Adjoint_vw(T)
% Adjoint for [v;w] ordering.
R = T(1:3,1:3);
p = T(1:3,4);
Ad = [R, hat3(p)*R; zeros(3), R];
end

function adx = adSE3_vw(xi)
% Lie algebra adjoint for [v;w] ordering.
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
