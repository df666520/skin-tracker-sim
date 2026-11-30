function out = pose_selection_experiment_core_minimal_strategy_v6(action,varargin)
%POSE_SELECTION_EXPERIMENT_CORE_MINIMAL_STRATEGY_V5 Shared core for KR300 strategy-comparison studies.
%
% Usage:
%   cfg   = pose_selection_experiment_core_minimal_strategy_v6('default_config');
%   setup = pose_selection_experiment_core_minimal_strategy_v6('prepare',cfg);
%   Bmeas = pose_selection_experiment_core_minimal_strategy_v6('make_noisy_pool', ...
%               cfg,setup,sigmaTrans_mm,sigmaRot_deg,noiseSeed);
%   obs   = pose_selection_experiment_core_minimal_strategy_v6('observability', ...
%               cfg,setup,indices);
%   run   = pose_selection_experiment_core_minimal_strategy_v6('calibrate', ...
%               cfg,setup,indices,Bmeas);
%   ref   = pose_selection_experiment_core_minimal_strategy_v6('exchange_refine', ...
%               cfg,setup,seedIndices,criterion,lambda);
%   obs   = pose_selection_experiment_core_minimal_strategy_v6('observability_v2', ...
%               cfg,setup,indices,lambda);
%
% The preparation stage fixes the physical robot realization, candidate pool,
% validation set, normalization, and the two greedy optimal pose sequences.
% Monte-Carlo drivers should call PREPARE only once so that sample-count/noise
% effects are not mixed with changes in the underlying robot/candidate pool.

switch lower(action)
    case 'greedy_dopt_from_increments'
        [Hinc,epsilon,Ns,cfg] = deal(varargin{:});
        out.selectedIndices = greedySelectPoseSet(Hinc,Ns,epsilon,'full_dopt',cfg.poseSelection.eta,0);
        out.epsilon = epsilon;
        out.criterion = "full_dopt";
    case 'select_from_increments'
        % Published two-stage rule on caller-supplied per-pose H_i.
        [Hinc,epsilon,Ns,lambda,cfg] = deal(varargin{:});
        seedSet = greedySelectPoseSet(Hinc,Ns,epsilon,'full_dopt',cfg.poseSelection.eta,0);
        ex = cfg.poseSelection.exchange;
        out = exchangeRefinePoseSet(Hinc,seedSet,epsilon,'x_conditional', ...
            cfg.poseSelection.eta,lambda,0.5,ex.maxPasses,ex.improvementTolerance,false);
        out.epsilon = epsilon;
    case 'default_config'
        out = defaultExperimentConfig();

    case 'prepare'
        cfg = varargin{1};
        out = prepareExperiment(cfg);

    case 'make_noisy_pool'
        cfg = varargin{1}; %#ok<NASGU>
        setup = varargin{2};
        sigmaTrans_mm = varargin{3};
        sigmaRot_deg = varargin{4};
        noiseSeed = varargin{5};
        state = rng;
        rng(noiseSeed,'twister');
        if sigmaTrans_mm==0 && sigmaRot_deg==0
            Bmeas = setup.Bcand_true;
        else
            Bmeas = addPoseNoise(setup.Bcand_true,sigmaTrans_mm,sigmaRot_deg);
        end
        rng(state);
        out = Bmeas;

    case 'observability'
        cfg = varargin{1};
        setup = varargin{2};
        indices = varargin{3};
        out = evaluateSelectedInformation(setup.poseInfo.Hinc,indices, ...
            setup.poseInfo.epsilon,cfg.poseSelection.eta);

    case 'calibrate'
        cfg = varargin{1};
        setup = varargin{2};
        indices = varargin{3};
        Bcand_meas = varargin{4};
        out = calibrateSelectedSet(cfg,setup,indices,Bcand_meas);

    case 'exchange_refine'
        cfg = varargin{1};
        setup = varargin{2};
        seedIndices = varargin{3};
        criterion = varargin{4};
        if numel(varargin) >= 5
            lambda = varargin{5};
        else
            lambda = 0;
        end
        if numel(varargin) >= 6
            omegaX = varargin{6};
        else
            omegaX = 0.5;
        end
        out = exchangeRefinePoseSet(setup.poseInfo.Hinc,seedIndices, ...
            setup.poseInfo.epsilon,criterion,cfg.poseSelection.eta,lambda,omegaX, ...
            cfg.poseSelection.exchange.maxPasses, ...
            cfg.poseSelection.exchange.improvementTolerance, ...
            cfg.poseSelection.exchange.verbose);

    case 'observability_v2'
        % Backward-compatible X-conditional metric.
        cfg = varargin{1};
        setup = varargin{2};
        indices = varargin{3};
        lambda = varargin{4};
        out = evaluateSelectedInformation(setup.poseInfo.Hinc,indices, ...
            setup.poseInfo.epsilon,cfg.poseSelection.eta);
        out.phiV2 = strategyScore(out.H,setup.poseInfo.epsilon,'x_conditional',lambda,0.5);
        out.lambda = lambda;

    case 'observability_strategy'
        cfg = varargin{1};
        setup = varargin{2};
        indices = varargin{3};
        criterion = varargin{4};
        if numel(varargin) >= 5, lambda = varargin{5}; else, lambda = 0; end
        if numel(varargin) >= 6, omegaX = varargin{6}; else, omegaX = 0.5; end
        out = evaluateSelectedInformation(setup.poseInfo.Hinc,indices, ...
            setup.poseInfo.epsilon,cfg.poseSelection.eta);
        out.strategyScore = strategyScore(out.H,setup.poseInfo.epsilon,criterion,lambda,omegaX);
        out.criterion = string(criterion);
        out.lambda = lambda;
        out.omegaX = omegaX;

    otherwise
        error('Unknown action: %s',action);
end
end

function cfg = defaultExperimentConfig()
% Defaults reproduce the current KR300 Lie-PoE simulation and pose selector.
    cfg.masterSeed = 42;
    cfg.numValidationSamples  = 40;
    cfg.maxIterations         = 50;
    cfg.stepTolerance         = 1e-10;
    cfg.costTolerance         = 1e-12;
    cfg.initialLambda         = 1e-3;
    cfg.maxLMTrials           = 12;
    cfg.characteristicLength  = 1000.0;
    cfg.checkJacobian         = true;
    cfg.jacobianCheckColumns  = 30;

    % Minimal physical parameterization: 6 revolute axes x 4 DOF + 6 hand-eye DOF.
    cfg.parameterization.mode          = "minimal_revolute";
    cfg.parameterization.numJoints     = 6;
    cfg.parameterization.axisDof       = 4;
    cfg.parameterization.nKinematic    = 24;
    cfg.parameterization.nHandEye      = 6;
    cfg.parameterization.totalDim      = 30;

    cfg.axisPointStd_mm        = 1.5/10;
    cfg.axisDirectionStd_deg   = 0.08/10;
    cfg.initialXTranslation_mm = [8;-6;5]/10;
    cfg.initialXRotation_deg   = [0.40;-0.30;0.50]/10;

    cfg.yError.enable          = false;
    cfg.yError.translation_mm  = [0.10;-0.10;0.10];
    cfg.yError.rotation_deg    = [0.005;-0.005;0.005];

    cfg.sampleRangeDeg = [ ...
        -90,  90; ...
       -120, -60; ...
          0, 140; ...
       -180, 180; ...
        -95,  95; ...
        -90,  90];

    cfg.poseSelection.numCandidates  = 400;
    cfg.poseSelection.maxSelected    = 30;
    cfg.poseSelection.eta            = 0.5;
    cfg.poseSelection.regularization = 1e-8;
    cfg.poseSelection.minColumnRMS   = 1e-12;
    cfg.poseSelection.progressEvery  = 0;

    % 1-for-1 exchange refinement. The seed set is fixed and one selected
    % pose is swapped with one unselected candidate whenever the requested
    % criterion improves. Best-improvement exchange is used each pass.
    cfg.poseSelection.exchange.maxPasses = 15;
    cfg.poseSelection.exchange.improvementTolerance = 1e-10;
    cfg.poseSelection.exchange.verbose = true;

    cfg.runtime.verbosePreparation = true;
    cfg.runtime.verboseSelection   = false;
    cfg.runtime.verboseSolver      = false;
end

function setup = prepareExperiment(cfg)
% Generate one fixed robot realization, candidate pool, validation set, and
% precompute the D-opt / coupling-aware greedy sequences up to maxSelected.
    rng(cfg.masterSeed,'twister');

    model = makeKR300NominalModel();
    xi_nom  = model.xi_nom;
    p_nom   = model.p_nom;
    w_nom   = model.w_nom;
    M_fixed = model.M;
    Y_true  = model.Y;
    X_true  = model.X_true;

    Y_used = Y_true;
    if cfg.yError.enable
        dy = [cfg.yError.translation_mm;cfg.yError.rotation_deg*pi/180];
        Y_used = ExpSE3_vw(dy)*Y_true;
    end

    [xi_true,p_true,w_true] = perturbJointAxes( ...
        p_nom,w_nom,cfg.axisPointStd_mm,cfg.axisDirectionStd_deg);

    [qCand,qCandControllerDeg] = sampleKR300JointAngles( ...
        cfg.poseSelection.numCandidates,cfg.sampleRangeDeg);
    [qVal,qValControllerDeg] = sampleKR300JointAngles( ...
        cfg.numValidationSamples,cfg.sampleRangeDeg);

    Bcand_true = generateMeasurements(qCand,xi_true,M_fixed,X_true,Y_true);
    Bval_true  = generateMeasurements(qVal,xi_true,M_fixed,X_true,Y_true);

    xi0 = canonicalizeRevoluteTwists(xi_nom);
    deltaX0 = [cfg.initialXTranslation_mm;cfg.initialXRotation_deg*pi/180];
    X0 = ExpSE3_vw(deltaX0)*X_true;
    xi_x0 = LogSE3_vw(X0);

    pre = evaluateCalibration(qVal,Bval_true,xi0,X0, ...
        xi_true,X_true,M_fixed,Y_true,Y_used);

    poseInfo = preparePoseSelectionInformation( ...
        qCand,xi0,xi_x0,M_fixed,Y_used,cfg);

    if cfg.checkJacobian
        [relJacErr,maxColErr] = checkMinimalRevoluteJacobian( ...
            qCand(1,:),xi0,xi_x0,M_fixed,Y_used,cfg.jacobianCheckColumns);
    else
        relJacErr = NaN; maxColErr = NaN;
    end

    NsMax = cfg.poseSelection.maxSelected;
    if NsMax > cfg.poseSelection.numCandidates
        error('maxSelected cannot exceed numCandidates.');
    end

    if cfg.runtime.verboseSelection
        [idxDopt,histDopt] = greedySelectPoseSet( ...
            poseInfo.Hinc,NsMax,poseInfo.epsilon,'full_dopt', ...
            cfg.poseSelection.eta,max(cfg.poseSelection.progressEvery,1));
        [idxCA,histCA] = greedySelectPoseSet( ...
            poseInfo.Hinc,NsMax,poseInfo.epsilon,'coupling_dopt', ...
            cfg.poseSelection.eta,max(cfg.poseSelection.progressEvery,1));
    else
        evalc('[idxDopt,histDopt] = greedySelectPoseSet(poseInfo.Hinc,NsMax,poseInfo.epsilon,''full_dopt'',cfg.poseSelection.eta,0);');
        evalc('[idxCA,histCA] = greedySelectPoseSet(poseInfo.Hinc,NsMax,poseInfo.epsilon,''coupling_dopt'',cfg.poseSelection.eta,0);');
    end

    setup.cfgPrepared = cfg;
    setup.model = model;
    setup.xi_true = xi_true;
    setup.p_true = p_true;
    setup.w_true = w_true;
    setup.X_true = X_true;
    setup.Y_true = Y_true;
    setup.Y_used = Y_used;
    setup.M_fixed = M_fixed;
    setup.xi0 = xi0;
    setup.xi_x0 = xi_x0;
    setup.X0 = X0;
    setup.qCand = qCand;
    setup.qCandControllerDeg = qCandControllerDeg;
    setup.qVal = qVal;
    setup.qValControllerDeg = qValControllerDeg;
    setup.Bcand_true = Bcand_true;
    setup.Bval_true = Bval_true;
    setup.pre = pre;
    setup.poseInfo = poseInfo;
    setup.selection.dopt.sequence = idxDopt;
    setup.selection.dopt.history = histDopt;
    setup.selection.couplingAware.sequence = idxCA;
    setup.selection.couplingAware.history = histCA;
    setup.jacobianCheck.relativeError = relJacErr;
    setup.jacobianCheck.maxColumnError = maxColErr;

    if cfg.runtime.verbosePreparation
        fprintf('\n============================================================\n');
        fprintf('Prepared KR300 pose-selection experiment\n');
        fprintf('Candidate pool        : %d\n',size(qCand,1));
        fprintf('Validation set        : %d\n',size(qVal,1));
        fprintf('Greedy sequence length: %d\n',NsMax);
        fprintf('Pool information rank : %d / %d\n',poseInfo.poolMetrics.rank,cfg.parameterization.totalDim);
        fprintf('Pool condition number : %.3e\n',poseInfo.poolMetrics.condition);
        fprintf('Jacobian rel. error   : %.3e\n',relJacErr);
        fprintf('Jacobian max col error: %.3e\n',maxColErr);
        fprintf('============================================================\n\n');
    end
end

function run = calibrateSelectedSet(cfg,setup,indices,Bcand_meas)
    q = setup.qCand(indices,:);
    B = Bcand_meas(:,:,indices);
    if cfg.runtime.verboseSolver
        [xi_est,xi_x_est,history] = solveJointKinematicHandEyeMinimalRevolute( ...
            q,B,setup.xi0,setup.xi_x0,setup.M_fixed,setup.Y_used,cfg);
    else
        evalc('[xi_est,xi_x_est,history] = solveJointKinematicHandEyeMinimalRevolute(q,B,setup.xi0,setup.xi_x0,setup.M_fixed,setup.Y_used,cfg);');
    end
    X_est = ExpSE3_vw(xi_x_est);
    post = evaluateCalibration(setup.qVal,setup.Bval_true,xi_est,X_est, ...
        setup.xi_true,setup.X_true,setup.M_fixed,setup.Y_true,setup.Y_used);
    run.indices = indices;
    run.xi_est = xi_est;
    run.xi_x_est = xi_x_est;
    run.X_est = X_est;
    run.history = history;
    run.post = post;
end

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
         0, 0,0,   1];
    
    % Previous composite zero-configuration target pose ^B T_S(0).
    T_BS0 = M * X_true;
    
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

function [xi_est,xi_x_est,history] = solveJointKinematicHandEyeMinimalRevolute( ...
    q,Bmeas,xi0,xi_x0,M,Y,cfg)
% Joint LM estimation using the 4-DOF physical revolute-axis parameterization.
% Unknown dimension = 6 joints x 4 axis DOF + 6 hand-eye DOF = 30.

    xi = canonicalizeRevoluteTwists(xi0);
    xi_x = xi_x0;
    lambda = cfg.initialLambda;
    W6 = diag([ones(1,3)/cfg.characteristicLength, ones(1,3)]);
    n = size(xi,2);
    nParam = 4*n + 6;

    history.cost = [];
    history.stepNorm = [];
    history.lambda = [];
    history.rank = [];
    history.condition = [];
    history.parameterization = "minimal_revolute_axis_4d_plus_X_6d";
    history.numParameters = nParam;

    fprintf('--- Adaptive LM minimal-revolute joint optimization ---\n');
    for iter = 1:cfg.maxIterations
        [r,J] = buildGlobalSystemMinimalRevolute(q,Bmeas,xi,xi_x,M,Y,W6);
        cost = 0.5*(r'*r);

        H = J'*J;
        g = J'*r;
        D = diag(max(diag(H),1e-12));

        accepted = false;
        delta = zeros(nParam,1);
        candidateCost = cost;

        for trial = 1:cfg.maxLMTrials
            delta = (H + lambda*D) \ g;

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

        sJ = svd(J,'econ');
        tolRank = max(size(J))*eps(max(sJ));
        rankJ = sum(sJ > tolRank);
        condJ = sJ(1)/max(sJ(end),eps);

        history.cost(end+1,1) = cost;
        history.stepNorm(end+1,1) = norm(delta);
        history.lambda(end+1,1) = lambda;
        history.rank(end+1,1) = rankJ;
        history.condition(end+1,1) = condJ;

        fprintf(['Iter %2d | cost %.3e -> %.3e | ||d|| %.3e | ', ...
                 'lambda %.3e | rank %d/%d | %s\n'], ...
            iter,cost,candidateCost,norm(delta),lambda,rankJ,nParam, ...
            ternary(accepted,'accepted','rejected'));

        if ~accepted
            warning('Minimal-revolute LM failed to find a descending step.');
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

    [rFinal,JFinal] = buildGlobalSystemMinimalRevolute( ...
        q,Bmeas,xi,xi_x,M,Y,W6);
    sv = svd(JFinal,'econ');
    tolRank = max(size(JFinal))*eps(max(sv));
    history.finalRank = sum(sv > tolRank);
    history.finalCondition = sv(1)/max(sv(end),eps);
    history.finalJ = JFinal;
    history.finalResidual = rFinal;
    history.finalCost = 0.5*(rFinal'*rFinal);
    history.finalMaxAbsWNormMinusOne = 0;
    history.finalMaxAbsWDotV = 0;
    for k = 1:n
        vk = xi(1:3,k);
        wk = xi(4:6,k);
        history.finalMaxAbsWNormMinusOne = max( ...
            history.finalMaxAbsWNormMinusOne,abs(norm(wk)-1));
        history.finalMaxAbsWDotV = max( ...
            history.finalMaxAbsWDotV,abs(dot(wk,vk)));
    end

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

function [r,J] = buildGlobalSystemMinimalRevolute(q,Bmeas,xi,xi_x,M,Y,W6)
% Weighted residual/Jacobian for the 4-DOF-per-axis physical revolute model.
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

function [B,Jmin] = buildOneSampleMinimalRevolute(qi,xi,xi_x,M,Y)
% Project each verified 6D joint-twist differential block onto the
% 4D tangent space of the physical revolute-axis manifold.
[B,Jfull] = buildOneSample(qi,xi,xi_x,M,Y);
n = size(xi,2);
Jmin = zeros(6,4*n+6);
for k = 1:n
    Nk = revoluteAxisTangentMap(xi(:,k));
    Jmin(:,4*k-3:4*k) = Jfull(:,6*k-5:6*k)*Nk;
end
Jmin(:,4*n+1:4*n+6) = Jfull(:,6*n+1:6*n+6);
end

function B = predictOneSample(qi,xi,xi_x,M,Y)
P = eye(4);
for k = 1:size(xi,2)
    P = P * ExpSE3_vw(xi(:,k)*qi(k));
end
B = inv(Y) * P * M * ExpSE3_vw(xi_x);
end

function [relErr,maxColErr] = checkMinimalRevoluteJacobian( ...
    qi,xi,xi_x,M,Y,maxCols)
% Finite-difference verification of the 30D projected Jacobian.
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
            h = 1e-5;
        else
            h = 1e-8;
        end
        dAxis(c,k) = h;
        xiP = retractRevoluteTwists(xi,dAxis);
    else
        c = j-4*n;
        h = chooseFiniteDifferenceStep(c);
        xP(c) = xP(c)+h;
    end
    BP = predictOneSample(qi,xiP,xP,M,Y);
    Jnum(:,j) = LogSE3_vw(BP/B0)/h;
    colErr(j) = norm(Jnum(:,j)-Jana(:,j))/max(norm(Jana(:,j)),1e-12);
end
relErr = norm(Jnum-Jana(:,1:numCols),'fro')/ ...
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

%% ---------------- Minimal revolute-axis utilities ----------------------
function N = revoluteAxisTangentMap(xi)
% Local coordinates [drho1 drho2 dphi1 dphi2]^T.
[xic,~,w,E] = canonicalizeOneRevoluteTwist(xi);
v = xic(1:3);
Ntrans = [-hat3(w)*E; zeros(3,2)];
Nrot   = [-hat3(v)*E; -hat3(w)*E];
N = [Ntrans,Nrot];
end

function xiOut = retractRevoluteTwists(xiIn,deltaAxis)
n = size(xiIn,2);
if ~isequal(size(deltaAxis),[4,n])
    error('deltaAxis must be 4-by-n.');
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
    pNew = pNew - wNew*(wNew.'*pNew);
    xiOut(:,k) = [cross(pNew,wNew);wNew];
end
end

function xiOut = canonicalizeRevoluteTwists(xiIn)
xiOut = zeros(size(xiIn));
for k = 1:size(xiIn,2)
    xiOut(:,k) = canonicalizeOneRevoluteTwist(xiIn(:,k));
end
end

function [xiOut,p,w,E] = canonicalizeOneRevoluteTwist(xi)
vRaw = xi(1:3);
wRaw = xi(4:6);
sn = norm(wRaw);
if sn < 1e-12
    error('Invalid revolute twist: angular part is nearly zero.');
end
p = cross(wRaw,vRaw)/(sn^2);
w = wRaw/sn;
p = p-w*(w.'*p);
xiOut = [cross(p,w);w];
E = normalPlaneBasis(w);
end

function E = normalPlaneBasis(w)
w = w(:)/norm(w);
[~,idx] = min(abs(w));
a = zeros(3,1);
a(idx)=1;
e1 = cross(w,a);
e1 = e1/norm(e1);
e2 = cross(w,e1);
e2 = e2/norm(e2);
E = [e1,e2];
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


%% --------------------- Pose-selection utilities -------------------------
function info = preparePoseSelectionInformation(qCand,xi,xi_x,M,Y,cfg)
% Precompute fixed, normalized information increments H_i = Jbar_i'Jbar_i.
% The parameter scaling is computed once from the COMPLETE candidate pool.

    Nc = size(qCand,1);
    nParam = 4*size(xi,2)+6;
    W6 = diag([ones(1,3)/cfg.characteristicLength,ones(1,3)]);

    JwAll = zeros(6,nParam,Nc);
    colEnergy = zeros(nParam,1);

    for i = 1:Nc
        [~,Ji] = buildOneSampleMinimalRevolute(qCand(i,:),xi,xi_x,M,Y);
        Jw = W6*Ji;
        JwAll(:,:,i) = Jw;
        colEnergy = colEnergy + sum(Jw.^2,1)';
    end

    colRMS = sqrt(colEnergy/max(Nc,1));
    colRMS = max(colRMS,cfg.poseSelection.minColumnRMS);
    columnScale = 1./colRMS;

    Hinc = zeros(nParam,nParam,Nc);
    Hpool = zeros(nParam,nParam);
    for i = 1:Nc
        % Equivalent to Jbar = Jw * diag(columnScale), without forming diag.
        Jbar = JwAll(:,:,i).*columnScale';
        Hi = Jbar'*Jbar;
        Hi = 0.5*(Hi+Hi');
        Hinc(:,:,i) = Hi;
        Hpool = Hpool + Hi;
    end

    meanPoolInformation = trace(Hpool)/nParam;
    epsilon = cfg.poseSelection.regularization*max(meanPoolInformation,eps);

    info.Hinc = Hinc;
    info.Hpool = Hpool;
    info.columnRMS = colRMS;
    info.columnScale = columnScale;
    info.epsilon = epsilon;
    info.poolMetrics = informationMatrixMetrics(Hpool);
end

function [selected,history] = greedySelectPoseSet(Hinc,Ns,epsilon,mode,eta,progressEvery)
% Greedy selection from precomputed per-pose information increments.

    Nc = size(Hinc,3);
    nParam = size(Hinc,1);
    selected = zeros(1,Ns);
    used = false(1,Nc);
    H = zeros(nParam);

    history.score = nan(Ns,1);
    history.selectedIndex = nan(Ns,1);
    history.rhoCoupling = nan(Ns,1);
    history.rank = nan(Ns,1);
    history.condition = nan(Ns,1);

    for k = 1:Ns
        bestScore = -inf;
        bestIdx = 0;

        for j = 1:Nc
            if used(j)
                continue;
            end
            Htrial = H + Hinc(:,:,j);
            switch lower(mode)
                case 'full_dopt'
                    score = fullDOptimalScore(Htrial,epsilon);
                case 'coupling_dopt'
                    score = couplingAwareScore(Htrial,epsilon,eta);
                otherwise
                    error('Unknown pose-selection mode: %s',mode);
            end

            if score > bestScore
                bestScore = score;
                bestIdx = j;
            end
        end

        if bestIdx == 0
            error('Greedy pose selection failed at step %d.',k);
        end

        selected(k) = bestIdx;
        used(bestIdx) = true;
        H = H + Hinc(:,:,bestIdx);

        m = evaluateInformationMatrix(H,epsilon,eta);
        history.score(k) = bestScore;
        history.selectedIndex(k) = bestIdx;
        history.rhoCoupling(k) = m.rhoCoupling;
        history.rank(k) = m.rank;
        history.condition(k) = m.condition;

        if progressEvery > 0 && (k==1 || k==Ns || mod(k,progressEvery)==0)
            fprintf('  selected %3d / %3d | candidate %4d | score %.6e | rank %2d/%2d | rho %.4f\n', ...
                k,Ns,bestIdx,bestScore,m.rank,nParam,m.rhoCoupling);
        end
    end
end

function score = fullDOptimalScore(H,epsilon)
% Conventional D-optimal score on the complete normalized information matrix.
    n = size(H,1);
    Hreg = 0.5*(H+H') + epsilon*eye(n);
    score = logdetSPD(Hreg)/n;
end

function [score,details] = couplingAwareScore(H,epsilon,eta)
% Coupling-aware conditional D-optimal score.
% Parameter partition: 24 minimal revolute-axis parameters + 6 X parameters.

    nX = 6;
    nXi = size(H,1)-nX;
    Hreg = 0.5*(H+H') + epsilon*eye(size(H,1));

    A = Hreg(1:nXi,1:nXi);
    B = Hreg(1:nXi,nXi+1:end);
    D = Hreg(nXi+1:end,nXi+1:end);

    % Schur complements. Use linear solves, never explicit inverse.
    Sxi = A - B*(D\B');
    SX  = D - B'*(A\B);
    Sxi = 0.5*(Sxi+Sxi');
    SX  = 0.5*(SX+SX');

    phiXi = logdetSPD(Sxi)/nXi;
    phiX  = logdetSPD(SX)/nX;
    score = eta*phiXi + (1-eta)*phiX;

    if nargout > 1
        details.phiXi = phiXi;
        details.phiX = phiX;
    end
end

function score = strategyScore(H,epsilon,criterion,lambda,omegaX)
% Generalized strategy criteria for the coupled 24D-kinematic + 6D-X model.
%   full_dopt       : Phi_D
%   x_conditional   : Phi_D + lambda*Phi_{X|xi}
%   xi_conditional  : Phi_D + lambda*Phi_{xi|X}
%   bidirectional   : Phi_D + lambda*(omegaX*Phi_{X|xi} +
%                                     (1-omegaX)*Phi_{xi|X})
% Legacy name 'v2' is treated as x_conditional.
    phiD = fullDOptimalScore(H,epsilon);
    [~,details] = couplingAwareScore(H,epsilon,0.5);
    switch lower(criterion)
        case 'full_dopt'
            score = phiD;
        case {'v2','x_conditional'}
            score = phiD + lambda*details.phiX;
        case 'xi_conditional'
            score = phiD + lambda*details.phiXi;
        case 'bidirectional'
            if omegaX < 0 || omegaX > 1
                error('omegaX must satisfy 0 <= omegaX <= 1.');
            end
            score = phiD + lambda*(omegaX*details.phiX + (1-omegaX)*details.phiXi);
        otherwise
            error('Unknown strategy criterion: %s',criterion);
    end
end

function score = v2Score(H,epsilon,lambda)
% Legacy alias retained for compatibility.
    score = strategyScore(H,epsilon,'x_conditional',lambda,0.5);
end

function out = exchangeRefinePoseSet(Hinc,seedIndices,epsilon,criterion,eta,lambda,omegaX,maxPasses,tolImprove,verbose)
% Best-improvement 1-for-1 exchange refinement.
%
% Inputs
%   seedIndices : unique selected candidate indices, e.g. Full-D prefix.
%   criterion   : 'full_dopt', 'x_conditional', 'xi_conditional',
%                 'bidirectional', 'coupling_dopt', or legacy 'v2'.
%   lambda      : weight of the conditional-information term(s).
%   omegaX      : X weight in bidirectional criterion (0<=omegaX<=1).
%
% Each pass evaluates every selected/unselected 1-for-1 swap and accepts
% the single best improving exchange. The procedure stops at a 1-swap local
% optimum or maxPasses.

    Nc = size(Hinc,3);
    selected = seedIndices(:)';
    if numel(unique(selected)) ~= numel(selected)
        error('seedIndices must contain unique candidate indices.');
    end
    if any(selected < 1) || any(selected > Nc)
        error('seedIndices contain an out-of-range candidate index.');
    end

    nParam = size(Hinc,1);
    H = zeros(nParam);
    for k = 1:numel(selected)
        H = H + Hinc(:,:,selected(k));
    end

    currentScore = selectionCriterionScore(H,epsilon,criterion,eta,lambda,omegaX);
    initialScore = currentScore;
    initialIndices = selected;

    history.pass = [];
    history.scoreBefore = [];
    history.scoreAfter = [];
    history.removed = [];
    history.added = [];
    history.improvement = [];

    if verbose
        fprintf('\n--- 1-for-1 exchange refinement: %s ---\n',criterion);
        if any(strcmpi(criterion,{'v2','x_conditional','xi_conditional','bidirectional'}))
            fprintf('lambda = %.6g',lambda);
            if strcmpi(criterion,'bidirectional'), fprintf(' | omegaX = %.3f',omegaX); end
            fprintf('\n');
        end
        fprintf('seed score = %.9e | N = %d\n',currentScore,numel(selected));
    end

    for pass = 1:maxPasses
        used = false(1,Nc);
        used(selected) = true;
        unselected = find(~used);

        bestScore = currentScore;
        bestRemovePos = 0;
        bestAdd = 0;

        for ir = 1:numel(selected)
            Hminus = H - Hinc(:,:,selected(ir));
            for ia = 1:numel(unselected)
                cand = unselected(ia);
                Htrial = Hminus + Hinc(:,:,cand);
                score = selectionCriterionScore(Htrial,epsilon,criterion,eta,lambda,omegaX);
                if score > bestScore + tolImprove
                    bestScore = score;
                    bestRemovePos = ir;
                    bestAdd = cand;
                end
            end
        end

        if bestRemovePos == 0
            if verbose
                fprintf('pass %2d: no improving 1-for-1 exchange; stop.\n',pass);
            end
            break;
        end

        removed = selected(bestRemovePos);
        scoreBefore = currentScore;
        H = H - Hinc(:,:,removed) + Hinc(:,:,bestAdd);
        selected(bestRemovePos) = bestAdd;
        currentScore = bestScore;

        history.pass(end+1,1) = pass;
        history.scoreBefore(end+1,1) = scoreBefore;
        history.scoreAfter(end+1,1) = currentScore;
        history.removed(end+1,1) = removed;
        history.added(end+1,1) = bestAdd;
        history.improvement(end+1,1) = currentScore-scoreBefore;

        if verbose
            fprintf('pass %2d: remove %4d, add %4d | %.9e -> %.9e | gain %.3e\n', ...
                pass,removed,bestAdd,scoreBefore,currentScore,currentScore-scoreBefore);
        end
    end

    metrics = evaluateInformationMatrix(H,epsilon,eta);
    metrics.phiV2 = strategyScore(H,epsilon,'x_conditional',lambda,0.5);
    metrics.strategyScore = strategyScore(H,epsilon,criterion,lambda,omegaX);

    out.initialIndices = initialIndices;
    out.selectedIndices = selected;
    out.initialScore = initialScore;
    out.finalScore = currentScore;
    out.scoreGain = currentScore-initialScore;
    out.numAcceptedExchanges = numel(history.pass);
    out.history = history;
    out.metrics = metrics;
    out.criterion = criterion;
    out.lambda = lambda;
    out.omegaX = omegaX;
end

function score = selectionCriterionScore(H,epsilon,criterion,eta,lambda,omegaX)
    switch lower(criterion)
        case 'full_dopt'
            score = fullDOptimalScore(H,epsilon);
        case 'coupling_dopt'
            score = couplingAwareScore(H,epsilon,eta);
        case {'v2','x_conditional','xi_conditional','bidirectional'}
            score = strategyScore(H,epsilon,criterion,lambda,omegaX);
        otherwise
            error('Unknown exchange criterion: %s',criterion);
    end
end

function out = evaluateSelectedInformation(Hinc,indices,epsilon,eta)
    H = zeros(size(Hinc,1));
    for k = 1:numel(indices)
        H = H + Hinc(:,:,indices(k));
    end
    out = evaluateInformationMatrix(H,epsilon,eta);
    out.indices = indices;
end

function out = evaluateInformationMatrix(H,epsilon,eta)
    out = informationMatrixMetrics(H);
    out.fullDScore = fullDOptimalScore(H,epsilon);
    [out.phiCA,details] = couplingAwareScore(H,epsilon,eta);
    out.phiXiConditional = details.phiXi;
    out.phiXConditional = details.phiX;
    out.rhoCoupling = couplingCoefficient(H,epsilon);
    out.H = H;
end

function m = informationMatrixMetrics(H)
% Rank/condition of normalized stacked Jacobian from H = J'J.
    m.dimension = size(H,1);
    Hs = 0.5*(H+H');
    ev = real(eig(Hs));
    ev = sort(max(ev,0),'descend');

    if isempty(ev) || ev(1)<=0
        m.rank = 0;
        m.condition = inf;
        m.minSingular = 0;
        m.maxSingular = 0;
        return;
    end

    tol = max(size(H))*eps(ev(1));
    r = sum(ev > tol);
    m.rank = r;
    m.maxSingular = sqrt(ev(1));

    if r < size(H,1)
        m.minSingular = 0;
        m.condition = inf;
    else
        m.minSingular = sqrt(ev(end));
        m.condition = sqrt(ev(1)/max(ev(end),eps));
    end
end

function rho = couplingCoefficient(H,epsilon)
% Normalized cross-information coupling coefficient
%   rho = sigma_max(A^{-1/2} B D^{-1/2})
% evaluated using Cholesky whitening of the regularized diagonal blocks.

    nX = 6;
    nXi = size(H,1)-nX;
    Hreg = 0.5*(H+H') + epsilon*eye(size(H,1));
    A = Hreg(1:nXi,1:nXi);
    B = Hreg(1:nXi,nXi+1:end);
    D = Hreg(nXi+1:end,nXi+1:end);

    [RA,pA] = chol(A);
    [RD,pD] = chol(D);
    if pA~=0 || pD~=0
        rho = NaN;
        return;
    end

    % A = RA'RA, D = RD'RD. This is a valid whitening factorization.
    Gamma = RA'\B/RD;
    s = svd(Gamma,'econ');
    if isempty(s)
        rho = 0;
    else
        rho = min(1,max(0,s(1)));
    end
end

function value = logdetSPD(A)
% Stable natural log(det(A)) for a symmetric positive definite matrix.
    A = 0.5*(A+A');
    [R,p] = chol(A);
    if p~=0
        % Numerical fallback: clip very small/negative eigenvalues.
        e = real(eig(A));
        floorEig = max(max(abs(e))*1e-14,realmin);
        e = max(e,floorEig);
        value = sum(log(e));
    else
        value = 2*sum(log(diag(R)));
    end
end

function printPoseSetDiagnostics(name,m)
    fprintf('%-22s | rank %2d/%2d | cond %.3e | rho_c %.4f | Phi_D %.6f | Phi_CA %.6f\n', ...
        name,m.rank,m.dimension,m.condition,m.rhoCoupling,m.fullDScore,m.phiCA);
    fprintf('%-22s | Phi_xi|X %.6f | Phi_X|xi %.6f\n', ...
        '',m.phiXiConditional,m.phiXConditional);
end
