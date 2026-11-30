function [rankTable,equivalenceTable] = runGaugeAblation(cfg)
% Local rank and finite gauge checks for the AX=YB-initialized joint fit.
if nargin < 1
    cfg = struct();
end
here = fileparts(mfilename('fullpath'));
addpath(fullfile(fileparts(here),'KR300_joint_handeye_simulation'));
cfg.solver.mode = "joint_minimal_revolute";
cfg.keepFinalJacobian = true;
cfg.verbose = false;
cfg.checkJacobian = false;
cfg.saveResults = false;
cfg.makePlots = false;
r = runJointHandeyeCase(cfg,[],@estimateNominalAXYB);
X = r.X_est;
Y = r.Y_est;
M = r.M_fixed;
axes = r.xi_est;

% Use the solver's weighted, spatial pose differential at the same fit.
% For right perturbations of Y and M, the spatial blocks are -I and
% Ad(Y^-1 P(q) M), respectively, in [translation; rotation] order.
J = r.history.finalJ;
W = diag([ones(1,3)/r.cfg.characteristicLength,ones(1,3)]);
N = size(r.qCal,1);
Jy = repmat(-W,N,1);
Jm = zeros(6*N,6);
for i = 1:N
    H = Y \ (axisProduct(axes,r.qCal(i,:))*M);
    Jm(6*i-5:6*i,:) = W*adjoint(H);
end
cases = ["fixed_Y_M";"free_Y";"free_M";"free_Y_M"];
blocks = {J,[J,Jy],[J,Jm],[J,Jy,Jm]};
rankTable = table(cases,'VariableNames',{'Case'});
for k = 1:numel(blocks)
    A = blocks{k};
    s = svd(A./vecnorm(A),'econ');
    rankTable.Parameters(k) = size(A,2);
    rankTable.Rank(k) = nnz(s > 1e-10*s(1));
    rankTable.Nullity(k) = size(A,2)-rankTable.Rank(k);
    rankTable.SmallestRelativeSingularValue(k) = s(end)/s(1);
end

% Apply finite, non-identity transforms and compare unseen predictions.
G = [cosd(1),-sind(1),0,5; sind(1),cosd(1),0,-3; 0,0,1,2; 0,0,0,1];
D = [1,0,0,4; 0,cosd(2),-sind(2),2; 0,sind(2),cosd(2),-3; 0,0,0,1];
% Free Y: keep M, move the axes and compensate X. Free M: split MX again.
altAxes = {adjoint(G)*axes, axes};
altY = {G*Y,Y};
altM = {M,M*D};
altX = {M \ (G*M*X),D \ X};
equivalenceTable = table(cases(2:3),'VariableNames',{'Case'});
for k = 1:2
    changes = zeros(size(r.qVal,1),2);
    for i = 1:size(changes,1)
        q = r.qVal(i,:);
        B = Y \ (axisProduct(axes,q)*M*X);
        B2 = altY{k} \ (axisProduct(altAxes{k},q)*altM{k}*altX{k});
        changes(i,:) = poseDifference(B,B2);
    end
    dx = poseDifference(X,altX{k});
    equivalenceTable.XChange_mm(k) = dx(1);
    equivalenceTable.XChange_deg(k) = dx(2);
    equivalenceTable.MaxValChange_mm(k) = max(changes(:,1));
    equivalenceTable.MaxValChange_deg(k) = max(changes(:,2));
end
out = fullfile(here,'results');
if ~isfolder(out)
    mkdir(out);
end
writetable(rankTable,fullfile(out,'gauge_rank.csv'));
writetable(equivalenceTable,fullfile(out,'gauge_equivalence.csv'));
disp(rankTable);
disp(equivalenceTable);
end

function P = axisProduct(axes,q)
P = eye(4);
for j = 1:numel(q)
    P = P*expm(q(j)*[skew(axes(4:6,j)),axes(1:3,j); zeros(1,4)]);
end
end

function A = adjoint(T)
R = T(1:3,1:3);
A = [R,skew(T(1:3,4))*R; zeros(3),R];
end

function S = skew(v)
S = [0,-v(3),v(2); v(3),0,-v(1); -v(2),v(1),0];
end

function d = poseDifference(T,U)
R = T(1:3,1:3)'*U(1:3,1:3);
v = [R(3,2)-R(2,3); R(1,3)-R(3,1); R(2,1)-R(1,2)];
d = [norm(T(1:3,4)-U(1:3,4)), atan2d(norm(v),trace(R)-1)];
end
