function [selectedControllerDeg, info] = selectCalibrationPoses( ...
    candidateControllerDeg, numSamples, strategy)
%SELECTCALIBRATIONPOSES Select calibration poses from a candidate pool.
%
% strategy:
%   "random"          random subset from the pool
%   "joint_maximin"   greedy max-min distance in normalized joint space
%   "d_optimal"       greedy log-det maximization using nominal Jacobians

strategy = string(strategy);
numCandidates = size(candidateControllerDeg,1);
if numSamples > numCandidates
    error('numSamples exceeds the candidate pool size.');
end

switch strategy
    case "random"
        selectedIdx = randperm(numCandidates,numSamples);

    case "joint_maximin"
        selectedIdx = selectMaximinJoint(candidateControllerDeg,numSamples);

    case "d_optimal"
        selectedIdx = selectDOptimal(candidateControllerDeg,numSamples);

    otherwise
        error('Unknown pose selection strategy: %s', strategy);
end

selectedControllerDeg = candidateControllerDeg(selectedIdx,:);
info = evaluatePoseSelection(selectedControllerDeg, selectedIdx, strategy);
end

function selectedIdx = selectMaximinJoint(candidateControllerDeg,numSamples)
X = normalizeJointPool(candidateControllerDeg);
center = mean(X,1);
[~,firstIdx] = max(sum((X-center).^2,2));

selectedIdx = zeros(1,numSamples);
selectedIdx(1) = firstIdx;
remaining = true(size(X,1),1);
remaining(firstIdx) = false;
minDist2 = sum((X-X(firstIdx,:)).^2,2);

for i = 2:numSamples
    scores = minDist2;
    scores(~remaining) = -Inf;
    [~,idx] = max(scores);
    selectedIdx(i) = idx;
    remaining(idx) = false;
    dist2 = sum((X-X(idx,:)).^2,2);
    minDist2 = min(minDist2,dist2);
end
end

function selectedIdx = selectDOptimal(candidateControllerDeg,numSamples)
qCandidate = controllerDegToKR300PoE(candidateControllerDeg);
Jblocks = nominalJacobianBlocks(qCandidate);

Jall = vertcat(Jblocks{:});
colScale = sqrt(sum(Jall.^2,1));
colScale(colScale < eps) = 1;
for i = 1:numel(Jblocks)
    Jblocks{i} = Jblocks{i} ./ colScale;
end

p = size(Jblocks{1},2);
ridge = 1e-9;
H = ridge*eye(p);
selectedIdx = zeros(1,numSamples);
remaining = true(size(candidateControllerDeg,1),1);

for k = 1:numSamples
    bestScore = -Inf;
    bestIdx = NaN;
    for i = find(remaining).'
        Ji = Jblocks{i};
        score = logDetSymmetric(H + Ji'*Ji);
        if score > bestScore
            bestScore = score;
            bestIdx = i;
        end
    end

    selectedIdx(k) = bestIdx;
    remaining(bestIdx) = false;
    Jbest = Jblocks{bestIdx};
    H = H + Jbest'*Jbest;
end
end

function info = evaluatePoseSelection(selectedControllerDeg, selectedIdx, strategy)
q = controllerDegToKR300PoE(selectedControllerDeg);
Jblocks = nominalJacobianBlocks(q);
J = vertcat(Jblocks{:});
Jn = normalizeJacobianColumns(J);
obs = evaluateObservability(Jn);

X = normalizeJointPool(selectedControllerDeg);
if size(X,1) > 1
    D = pairwiseDistances(X);
    D(D == 0) = Inf;
    minPairDistance = min(D(:));
    meanPairDistance = mean(D(isfinite(D)));
else
    minPairDistance = NaN;
    meanPairDistance = NaN;
end

info = struct();
info.strategy = strategy;
info.selectedIdx = selectedIdx(:).';
info.predictedRank = obs.rank;
info.predictedConditionColumnNormalized = obs.condition;
info.predictedMinSingularColumnNormalized = obs.minSingular;
info.predictedLogDetJtJColumnNormalized = obs.logDetJtJ;
info.minPairDistance = minPairDistance;
info.meanPairDistance = meanPairDistance;
end

function X = normalizeJointPool(qControllerDeg)
lo = min(qControllerDeg,[],1);
hi = max(qControllerDeg,[],1);
span = hi - lo;
span(span < eps) = 1;
X = (qControllerDeg - lo) ./ span;
end

function D = pairwiseDistances(X)
N = size(X,1);
D = zeros(N,N);
for i = 1:N
    diff = X - X(i,:);
    D(:,i) = sqrt(sum(diff.^2,2));
end
end

function q = controllerDegToKR300PoE(qControllerDeg)
qDeg = qControllerDeg;
qDeg(:,2) = qDeg(:,2) + 90;
qDeg(:,3) = qDeg(:,3) - 90;
q = qDeg*pi/180;
end

function Jblocks = nominalJacobianBlocks(q)
model = makeNominalModel();
xi = model.xi_nom;
xi_x = LogSE3_vw(model.X_true);
M = model.M;
Y = model.Y;

N = size(q,1);
Jblocks = cell(N,1);
for i = 1:N
    Jblocks{i} = buildOneSampleJacobian(q(i,:),xi,xi_x,M,Y);
end

W6 = diag([ones(1,3)/1000.0, ones(1,3)]);
for i = 1:N
    Jblocks{i} = W6*Jblocks{i};
end
end

function J = buildOneSampleJacobian(qi,xi,xi_x,M,Y)
n = size(xi,2);
Yinv = Y \ eye(4);
prefix = Yinv;
J = zeros(6,6*n+6);

for k = 1:n
    Jlocal = qi(k) * LeftJacobianSE3_vw(xi(:,k)*qi(k));
    J(:,6*k-5:6*k) = Adjoint_vw(prefix) * Jlocal;
    prefix = prefix * ExpSE3_vw(xi(:,k)*qi(k));
end

H = prefix * M;
J(:,6*n+1:6*n+6) = Adjoint_vw(H) * LeftJacobianSE3_vw(xi_x);
end

function model = makeNominalModel()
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
    wk = w(:,k)/norm(w(:,k));
    xi(:,k) = [cross(p(:,k),wk); wk];
end

model.p_nom = p;
model.w_nom = w;
model.xi_nom = xi;
model.Y = [1,0,0,3000; ...
           0,1,0,-2800; ...
           0,0,1,1200; ...
           0,0,0,1];
model.X_true = [0,0,-1,-200; ...
                0,1, 0,   0; ...
                1,0, 0, 600; ...
                0,0, 0,   1];
model.M = [0, 0, 1, 1790; ...
           0, 1, 0,   0; ...
          -1, 0, 0, 1910; ...
           0, 0, 0,   1];
end

function obs = evaluateObservability(J)
s = svd(J,'econ');
if isempty(s)
    obs.rank = 0;
    obs.condition = Inf;
    obs.minSingular = 0;
    obs.logDetJtJ = -Inf;
    return;
end

tolRank = max(size(J))*eps(max(s));
obs.rank = sum(s > tolRank);
obs.condition = s(1)/max(s(end),eps);
obs.minSingular = s(end);
obs.logDetJtJ = 2*sum(log(max(s, realmin)));
end

function Jn = normalizeJacobianColumns(J)
colNorm = sqrt(sum(J.^2,1));
colNorm(colNorm < eps) = 1;
Jn = J ./ colNorm;
end

function y = logDetSymmetric(H)
[R,p] = chol((H+H')/2);
if p == 0
    y = 2*sum(log(max(diag(R),realmin)));
else
    s = svd(H);
    y = sum(log(max(s,realmin)));
end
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

function W = hat3(a)
a = a(:);
W = [0,-a(3),a(2); a(3),0,-a(1); -a(2),a(1),0];
end
