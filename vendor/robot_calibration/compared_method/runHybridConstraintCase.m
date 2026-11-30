function result = runHybridConstraintCase(r,opt)
% Xu et al., Advanced Engineering Informatics 70, 104192. Pose-data adaptation.
% Input r is the common KR300 trial. Only qCal, Bcal_meas and nominal
% geometry/initial X enter the fit. Validation starts after frame registration.
arguments
    r struct
    opt.Population (1,1) double {mustBeInteger,mustBeGreaterThan(opt.Population,1)} = 32
    opt.Iterations (1,1) double {mustBeInteger,mustBePositive} = 100
    opt.Radius (1,1) double {mustBePositive,mustBeFinite} = 0.1
end
root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root,'KR300_method_comparison'),fullfile(root,'KR300_HTM_simulation_full','POE2DH'));
h = convertNominalPoEToExtendedDH(r.model.xi_nom,r.M_fixed);
data = fixtureObservations(r.Bcal_meas);
q = r.qCal(data.poseIndex,:);
% Six MDH rows [alpha,a,theta,d] and six local hand-eye corrections.
% Scaled variables use millimetres and milliradians.
z = zeros(1,30);
residual = @(u) geometry(u,q,h,r.X_initial,data,false);
fitness = @(u) geometry(u,q,h,r.X_initial,data,true);
lambda = 1e-3;
v = residual(z);
lmCosts = norm(v)^2;
for it = 1:50
    J = zeros(numel(v),numel(z));
    for j = 1:numel(z)
        step = zeros(size(z));
        step(j) = 1e-4;
        J(:,j) = (residual(z+step)-residual(z-step))/(2*step(j));
    end
    % Augmented least squares avoids squaring the condition number when
    % the self-calibration constraints leave frame directions unobservable.
    dz = [J;sqrt(lambda)*eye(numel(z))] \ [-v;zeros(numel(z),1)];
    trial = z+dz';
    next = residual(trial);
    if norm(next) < norm(v)
        reduction = norm(v)^2-norm(next)^2;
        z = trial;
        v = next;
        lambda = max(1e-10,lambda/10);
        lmCosts(end+1) = norm(v)^2; %#ok<AGROW>
        if reduction < 1e-11*max(1,lmCosts(end-1))
            break;
        end
    else
        lambda = lambda*10;
        if norm(dz) < 1e-9, break; end
    end
end
result.lmParameters = z;
result.lmCosts = lmCosts;
stream = RandStream('mt19937ar','Seed',r.seed);
[z,result.bestFitness] = boundedICOA(fitness,z,opt,stream);
[C,Q,X] = batchMDHSensorPoses(z,r.qCal,h,r.X_initial);
% Internal geometric constraints are invariant to a common rigid motion.
% Register the estimated base to the tracker from TRAINING transforms only.
Ysamples = pagemrdivide(C,r.Bcal_meas);
[U,~,V] = svd(mean(Ysamples(1:3,1:3,:),3));
Y = [U*diag([1 1 sign(det(U*V'))])*V',mean(Ysamples(1:3,4,:),3); 0 0 0 1];
result.method = "hybrid_lm_icoh";
result.Q_est = Q;
result.X_est = X;
result.Y_est = Y;
result.htmModel = h;
result.options = opt;
result.fixture = data;
result.eval = evaluateKR300ComparisonMethodOnDataset(result,r,r.qVal,r.Bval_true);
end

function data = fixtureObservations(B)
% Table 2: three scans per group (AB, BC, CA). With an incomplete last
% group, use the final three poses so every calibration pose is represented.
n = size(B,3);
assert(n>=3,'Three distinct calibration poses are required.');
start = unique([1:3:n-2,n-2]);
idx = reshape(start+(0:2)',1,[]);
data.poseIndex = idx;
centers = [0 150 40; 0 0 120; 0 0 0]; % virtual fixture in tracker frame, mm
data.centers_mm = centers;
ids = [1 2 2 3 3 1];
world = repmat(reshape([centers(:,ids);ones(1,6)],4,2,3),1,1,numel(start));
data.local = pagemldivide(B(:,:,idx),world);
data.pairs = [1 3;1 4;1 5;2 4;2 5;2 6;3 5;3 6;4 6];
data.lengths = vecnorm(centers(:,ids(data.pairs(:,1)))-centers(:,ids(data.pairs(:,2))));
% Ten interpolated points per measured line, as in the paper's simulation.
t = linspace(0,1,10);
data.lineWeights = kron(eye(3),[1-t;t]);
end

function value = geometry(z,q,h,X0,data,hybrid)
C = batchMDHSensorPoses(z,q,h,X0);
p = pagemtimes(C(1:3,:,:),data.local);
p = reshape(p,3,6,[]);
dp = p(:,[1 2 4],:)-p(:,[6 3 5],:);
dd = vecnorm(p(:,data.pairs(:,1),:)-p(:,data.pairs(:,2),:),2,1)-data.lengths;
if ~hybrid
    value = [dp(:);dd(:)];
    return;
end
cloud = pagemtimes(p,data.lineWeights);
cloud = cloud-mean(cloud,2);
[U,~,~] = pagesvd(pagemtimes(cloud,'none',cloud,'transpose'));
planeDistances = pagemtimes(U(:,3,:),'transpose',cloud,'none');
value = mean(vecnorm(dp,2,1),'all')+mean(abs(dd),'all')+mean(abs(planeDistances),'all');
end

