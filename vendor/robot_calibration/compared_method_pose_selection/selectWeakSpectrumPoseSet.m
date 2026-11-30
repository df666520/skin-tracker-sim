function selection = selectWeakSpectrumPoseSet(Jpool, Ns, opt)
%SELECTWEAKSPECTRUMPOSESET Calibration-pose selection from 6-by-p-by-Nc Jacobians.
%
% Modes:
%   random           : user-supplied indices (or reproducible seed)
%   d_opt_greedy     : standard greedy regularized full D-optimality
%   d_opt_exchange   : the SAME D criterion + best-improvement 1-swap
%   conditional      : legacy (full D + lambda*Schur-X) 1-swap baseline
%   weak_spectrum    : NEW: D-opt exchange seed, then constrained E-opt
%
% Weak-spectrum problem (in fixed column-normalized coordinates):
%   maximize    lambda_min( sum_i Jbar_i'*Jbar_i )
%   subject to  phi_D(S) >= phi_D(S_D) + log(rho), |S|=Ns,
%   phi_D(S) = logdet(H(S)+epsilon*I)/p,  0 < rho <= 1.
% S_D is the D-optimal greedy+exchange reference set.
%
% An optional 'tail_harmonic' objective promotes the k weakest eigendirections
% instead of only the single weakest one. It uses the same D-retention bound.
%
% CRITICAL: all methods use the SAME fixed pool-wide column normalization
% (when enabled). This normalizes parameter coordinates for spectral metrics.
% The 6D measurement weighting is either length, identity, or noise covariance.
%
% Example:
%   s = selectWeakSpectrumPoseSet(Jpool,20,Mode="weak_spectrum", ...
%           MinRetainedDGeomMean=0.98,WeakObjective="min_eig");

arguments
    Jpool (:,:,:) double {mustBeReal,mustBeFinite}
    Ns (1,1) double {mustBeInteger,mustBePositive}
    opt.Mode (1,1) string {mustBeMember(opt.Mode, ...
        ["random","d_opt_greedy","d_opt_exchange","conditional","weak_spectrum"])} = "weak_spectrum"
    opt.Weighting (1,1) string {mustBeMember(opt.Weighting, ...
        ["length","identity","noise"])} = "length"
    opt.CharacteristicLength (1,1) double {mustBePositive,mustBeFinite} = 1000
    opt.NoiseTranslationStd_mm (1,1) double {mustBePositive,mustBeFinite} = 0.1
    opt.NoiseRotationStd_deg (1,1) double {mustBePositive,mustBeFinite} = 0.01
    opt.ColumnNormalize (1,1) logical = true
    opt.MinColumnRMS (1,1) double {mustBePositive,mustBeFinite} = 1e-12
    opt.Regularization (1,1) double {mustBePositive,mustBeFinite} = 1e-8
    opt.MinRetainedDGeomMean (1,1) double {mustBePositive,mustBeFinite} = 0.98
    opt.WeakObjective (1,1) string {mustBeMember(opt.WeakObjective, ...
        ["min_eig","tail_harmonic"])} = "min_eig"
    opt.WeakTailCount (1,1) double {mustBeInteger,mustBePositive} = 3
    opt.MaxPasses (1,1) double {mustBeInteger,mustBeNonnegative} = 15
    opt.ImprovementTolerance (1,1) double {mustBeFinite,mustBeNonnegative} = 1e-10
    opt.ConditionalLambda (1,1) double {mustBeFinite,mustBeNonnegative} = 0.1
    opt.RandomIndices (1,:) double = double.empty(1,0)
    opt.RandomSeed (1,1) double {mustBeInteger,mustBeNonnegative} = 42
    opt.Verbose (1,1) logical = false
end

t0 = tic;
assert(size(Jpool,1)==6, 'Jpool must be 6 x p x numberOfCandidates.');
p = size(Jpool,2);
Nc = size(Jpool,3);
assert(Ns<=Nc, 'Ns exceeds candidate pool size.');
assert(opt.MinRetainedDGeomMean<=1, 'MinRetainedDGeomMean must be <= 1.');
assert(opt.WeakTailCount<=p, 'WeakTailCount cannot exceed parameter dimension.');

switch opt.Weighting
    case "length"
        W = diag([ones(1,3)/opt.CharacteristicLength,ones(1,3)]);
    case "identity"
        W = eye(6);
    case "noise"
        W = diag([ones(1,3)/opt.NoiseTranslationStd_mm, ...
            ones(1,3)/(opt.NoiseRotationStd_deg*pi/180)]);
end

Jw = pagemtimes(W,Jpool);
if opt.ColumnNormalize
    columnRMS = reshape(sqrt(sum(sum(Jw.^2,1),3)/Nc),[],1);
    columnScale = 1./max(columnRMS,opt.MinColumnRMS);
else
    columnRMS = ones(p,1);
    columnScale = ones(p,1);
end
Jbar = Jw .* reshape(columnScale,1,p,1);
Hinc = pagemtimes(Jbar,'transpose',Jbar,'none');
Hpool = sum(Hinc,3);
epsilon = opt.Regularization * max(trace(Hpool)/p,eps);

% Use the existing, published-style greedy D-optimal rule for the seed.
% This ensures exact comparability with the pre-existing implementation.
design = pose_selection_experiment_core_minimal_strategy_v6('default_config');
design.poseSelection.exchange.maxPasses = opt.MaxPasses;
design.poseSelection.exchange.improvementTolerance = opt.ImprovementTolerance;
design.poseSelection.exchange.verbose = opt.Verbose;

initialIndices = [];
numAccepted = 0;
searchHistory = struct('removed',[],'added',[],'objectiveBefore',[], ...
    'objectiveAfter',[],'dScoreAfter',[]);
referenceDScore = NaN;
referenceWeakScore = NaN;

switch opt.Mode
    case "random"
        if isempty(opt.RandomIndices)
            stream = RandStream('mrg32k3a','Seed',opt.RandomSeed);
            order = randperm(stream,Nc);
            selected = order(1:Ns);
        else
            selected = opt.RandomIndices(:)';
        end
        initialIndices = selected;

    case {"d_opt_greedy","d_opt_exchange","weak_spectrum"}
        base = pose_selection_experiment_core_minimal_strategy_v6( ...
            'greedy_dopt_from_increments',Hinc,epsilon,Ns,design);
        selected = base.selectedIndices(:)';
        initialIndices = selected;
        if opt.Mode ~= "d_opt_greedy"
            [selected,hD] = improveOneSwap(Hinc,selected,epsilon, ...
                "dopt",NaN,opt);
            numAccepted = numAccepted + numel(hD.removed);
            searchHistory.dOptimal = hD;
        end
        referenceDScore = scoreD(accumulateH(Hinc,selected),epsilon);
        referenceWeakScore = scoreWeak(accumulateH(Hinc,selected), ...
            opt.WeakObjective,opt.WeakTailCount);
        if opt.Mode == "weak_spectrum"
            [selected,hW] = improveOneSwap(Hinc,selected,epsilon, ...
                "weak",referenceDScore,opt);
            numAccepted = numAccepted + numel(hW.removed);
            searchHistory.weak = hW;
        end

    case "conditional"
        legacy = pose_selection_experiment_core_minimal_strategy_v6( ...
            'select_from_increments',Hinc,epsilon,Ns, ...
            opt.ConditionalLambda,design);
        selected = legacy.selectedIndices(:)';
        initialIndices = legacy.initialIndices(:)';
        numAccepted = legacy.numAcceptedExchanges;
        searchHistory.legacyConditional = legacy.history;
end

assert(numel(selected)==Ns && numel(unique(selected))==Ns && ...
    all(selected>=1) && all(selected<=Nc),'Invalid selection result.');
H = accumulateH(Hinc,selected);
dscore = scoreD(H,epsilon);
weakScore = scoreWeak(H,opt.WeakObjective,opt.WeakTailCount);
e = real(eig(0.5*(H+H')));
e = sort(max(e,0),'ascend');
maxEig = e(end);
minEig = e(1);
rankTol = 1e-10*max(maxEig,eps);
numericalRank = sum(e>rankTol);
if minEig<=rankTol
    condJacobian = inf;
else
    condJacobian = sqrt(maxEig/minEig);
end
if ~isfinite(referenceDScore)
    dRetentionRatio = NaN;
else
    dRetentionRatio = exp(dscore-referenceDScore);
end
if opt.Mode == "weak_spectrum"
    assert(dscore>=referenceDScore+log(opt.MinRetainedDGeomMean)-1e-8, ...
        'D-optimal information-retention constraint was violated.');
    assert(weakScore>=referenceWeakScore-1e-8*max(1,referenceWeakScore), ...
        'Weak-direction score unexpectedly decreased.');
end

selection.selectedIndices = selected;
selection.initialIndices = initialIndices;
selection.mode = opt.Mode;
selection.criterion = opt.Mode;
selection.weighting = opt.Weighting;
selection.nParameters = p;
selection.nCandidates = Nc;
selection.epsilon = epsilon;
selection.columnScale = columnScale;
selection.columnRMS = columnRMS;
selection.informationMatrix = H;
selection.eigenvalues = e;
selection.minEigenvalue = minEig;
selection.maxEigenvalue = maxEig;
selection.minSingularValue = sqrt(minEig);
selection.maxSingularValue = sqrt(maxEig);
selection.jacobianCondition = condJacobian;
selection.informationRank = numericalRank;
selection.dScore = dscore;
selection.weakScore = weakScore;
selection.referenceDScore = referenceDScore;
selection.referenceWeakScore = referenceWeakScore;
selection.dRetentionRatio = dRetentionRatio;
selection.minRetainedDGeomMean = opt.MinRetainedDGeomMean;
selection.weakObjective = opt.WeakObjective;
selection.weakTailCount = opt.WeakTailCount;
selection.numAcceptedExchanges = numAccepted;
selection.numDOptExchanges = 0;
selection.numWeakExchanges = 0;
if isfield(searchHistory,'dOptimal')
    selection.numDOptExchanges = numel(searchHistory.dOptimal.removed);
end
if isfield(searchHistory,'weak')
    selection.numWeakExchanges = numel(searchHistory.weak.removed);
end
selection.history = searchHistory;
selection.selectionTime_sec = toc(t0);

if opt.Verbose
    fprintf('%s | %d poses | rank %d/%d | D %.6f | minEig %.3e | cond(J) %.3e | swaps %d\n', ...
        char(opt.Mode),Ns,numericalRank,p,dscore,minEig,condJacobian,numAccepted);
end
end

function H = accumulateH(Hinc,indices)
H = zeros(size(Hinc,1));
for k = indices(:)'
    H = H + Hinc(:,:,k);
end
H = 0.5*(H+H');
end

function value = scoreD(H,epsilon)
p = size(H,1);
M = 0.5*(H+H')+epsilon*eye(p);
[R,flag] = chol(M);
if flag~=0
    error('Regularized information matrix is not SPD; check normalization.');
end
value = 2*sum(log(diag(R)))/p;
end

function value = scoreWeak(H,objective,k)
e = sort(max(real(eig(0.5*(H+H'))),0),'ascend');
switch objective
    case "min_eig"
        value = e(1);
    case "tail_harmonic"
        % Dimension-consistent harmonic mean of the k smallest eigenvalues.
        % Zero directions give score zero. Stabilization is numerical only.
        floorVal = max(e(end),1)*1e-15;
        value = k/sum(1./max(e(1:k),floorVal));
end
end

function [selected,hist] = improveOneSwap(Hinc,selected,epsilon,kind,dRef,opt)
% Exact best-improvement 1-for-1 search; no changes to the initial N.
Nc = size(Hinc,3);
H = accumulateH(Hinc,selected);
if kind=="dopt"
    current = scoreD(H,epsilon);
else
    current = scoreWeak(H,opt.WeakObjective,opt.WeakTailCount);
end
hist = struct('removed',[],'added',[],'objectiveBefore',[], ...
    'objectiveAfter',[],'dScoreAfter',[]);
for pass = 1:opt.MaxPasses
    used = false(1,Nc); used(selected) = true;
    remaining = find(~used);
    bestValue = current;
    bestPos = 0;
    bestIndex = 0;
    bestD = NaN;
    for pos = 1:numel(selected)
        Hminus = H - Hinc(:,:,selected(pos));
        for candidate = remaining
            Htrial = Hminus + Hinc(:,:,candidate);
            Htrial = 0.5*(Htrial+Htrial');
            if kind=="dopt"
                d = scoreD(Htrial,epsilon);
                value = d;
            else
                d = scoreD(Htrial,epsilon);
                if d < dRef + log(opt.MinRetainedDGeomMean) - 1e-12
                    continue;
                end
                value = scoreWeak(Htrial,opt.WeakObjective,opt.WeakTailCount);
            end
            if kind=="dopt"
                tolerance = opt.ImprovementTolerance*max(1,abs(current));
            else
                % Eigenvalue scores can be tiny; a unit-scale tolerance
                % would suppress ALL weak-direction refinements.
                tolerance = max( ...
                    opt.ImprovementTolerance*max(abs(current),1e-6), ...
                    50*eps(max(1,norm(H,2))));
            end
            if value > bestValue + tolerance
                bestValue = value;
                bestPos = pos;
                bestIndex = candidate;
                bestD = d;
            end
        end
    end
    if bestPos==0
        break;
    end
    old = selected(bestPos);
    hist.removed(end+1,1) = old;
    hist.added(end+1,1) = bestIndex;
    hist.objectiveBefore(end+1,1) = current;
    hist.objectiveAfter(end+1,1) = bestValue;
    hist.dScoreAfter(end+1,1) = bestD;
    selected(bestPos) = bestIndex;
    H = accumulateH(Hinc,selected);
    current = bestValue;
    if opt.Verbose
        fprintf('  %s swap %d: %d -> %d; score %.5g, phiD %.5g\n', ...
            char(kind),pass,old,bestIndex,bestValue,bestD);
    end
end
end
