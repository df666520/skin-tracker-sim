function result = runPoseICOACase(r,opt)
% Direct ICOA with a pose/fixed-Y or a measured-point/free-Y objective.
arguments
    r struct
    opt.Population (1,1) double {mustBeInteger,mustBeGreaterThan(opt.Population,1)} = 40
    opt.Iterations (1,1) double {mustBeInteger,mustBePositive} = 200
    opt.Radius (1,1) double {mustBePositive,mustBeFinite} = 2
    opt.Mode (1,1) string {mustBeMember(opt.Mode,["pose_fixed_y","point_free_y"])} = "pose_fixed_y"
end
root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root,'KR300_method_comparison'),fullfile(root,'KR300_HTM_simulation_full','POE2DH'));
h = convertNominalPoEToExtendedDH(r.model.xi_nom,r.M_fixed);
% Append the home configuration for F(q)/F(0)*M. This anchors the
% terminal transform to M even when trial link parameters change.
q = [r.qCal;zeros(1,6)];
L = r.cfg.characteristicLength;
Yinv = r.Y_used \ eye(4);
pointMode = opt.Mode == "point_free_y";
if pointMode
    observed = reshape(r.Bcal_meas(1:3,4,:),3,[]);
    objective = @(z) pointCost(z,q,h,r.X_initial,r.M_fixed,r.Y_used,observed);
    % The origin observes only the translation of X. Choose R_X0 as
    % representative of the equivalent hand-eye rotations.
    center = zeros(1,33); % 24 MDH + 3 local X translation + 6 local Y
else
    objective = @(z) poseCost(z,q,h,r.X_initial,r.M_fixed,Yinv,r.Bcal_meas,L);
    center = zeros(1,30);
end
stream = RandStream('mt19937ar','Seed',r.seed);
[z,history] = boundedICOA(objective,center,opt,stream);
Y = r.Y_used;
modelParams = z;
result.method = "mdh_pose_icoa";
if pointMode
    Y = Y*localRigidCorrection(z(28:33));
    Yinv = Y \ eye(4);
    modelParams = [z(1:27),0,0,0];
    result.method = "mdh_point_icoa_free_y";
end
[~,Q,X,homeCorrection] = prediction(modelParams,q,h,r.X_initial,r.M_fixed,Yinv);
h.Htool = h.Htool*homeCorrection;
result.Q_est = Q;
result.X_est = X;
result.Y_initial = r.Y_used;
result.Y_est = Y;
result.M_fixed = r.M_fixed;
result.htmModel = h;
result.parameters = z;
result.bestFitness = history;
result.options = opt;
result.eval = evaluateKR300ComparisonMethodOnDataset(result,r,r.qVal,r.Bval_true);
end

function cost = pointCost(z,q,h,X0,M,Y0,observed)
Y = Y0*localRigidCorrection(z(28:33));
B = prediction([z(1:27),0,0,0],q,h,X0,M,Y \ eye(4));
delta = reshape(B(1:3,4,:),3,[])-observed;
cost = mean(sum(delta.^2,1)); % squared Euclidean distance, mm^2
end

function [B,Q,X,correction] = prediction(z,q,h,X0,M,Yinv)
[C,Q,X] = batchMDHSensorPoses(z,q,h,X0);
F0 = C(:,:,end)/X;
correction = F0 \ M;
B = pagemtimes(pagemtimes(Yinv,C(:,:,1:end-1)),X \ (correction*X));
end

function cost = poseCost(z,q,h,X0,M,Yinv,meas,L)
B = prediction(z,q,h,X0,M,Yinv);
% Same spatial pose-error convention as runJointHandeyeCase:
% E = B_meas / B_pred, residual = [rho/L;phi], [rho;phi] = Log(E).
R = pagemtimes(meas(1:3,1:3,:),'none',B(1:3,1:3,:),'transpose');
p = reshape(meas(1:3,4,:)-pagemtimes(R,B(1:3,4,:)),3,[]);
w = reshape([R(3,2,:)-R(2,3,:);R(1,3,:)-R(3,1,:);R(2,1,:)-R(1,2,:)],3,[])/2;
s = vecnorm(w);
c = reshape((R(1,1,:)+R(2,2,:)+R(3,3,:)-1)/2,1,[]);
theta = atan2(s,c);
phi = w;
regular = theta > 1e-8;
phi(:,regular) = w(:,regular).*(theta(regular)./max(s(regular),realmin));
v = cross(phi,p,1);
a = ones(size(theta))/12;
large = theta > 1e-3;
a(large) = (1-0.5*theta(large).*cot(0.5*theta(large)))./theta(large).^2;
rho = p-0.5*v+cross(phi,v,1).*a;
for i = find(pi-theta < 1e-6)
    Elog = real(logm(meas(:,:,i)/B(:,:,i)));
    rho(:,i) = Elog(1:3,4);
    phi(:,i) = [Elog(3,2);Elog(1,3);Elog(2,1)];
end
cost = 0.5*(sum((rho/L).^2,'all')+sum(phi.^2,'all'));
end
