function [X,Y] = estimateNominalAXYB(A,B)
% Absolute-pose robot-world/hand-eye calibration, A_i X = Y B_i.
% A contains nominal flange poses; B contains measured calibration poses.
N = size(A,3);
if N < 3 || ~isequal(size(A),size(B)) || size(A,1) ~= 4 || size(A,2) ~= 4
    error('Supply at least three paired 4-by-4 poses.');
end
% vec(Ry) = (Rb kron Ra) vec(Rx). Estimate the dominant vector pair.
C = zeros(9);
L = zeros(3*N,6);
rhs = zeros(3*N,1);
for i = 1:N
    Ra = A(1:3,1:3,i);
    C = C + kron(B(1:3,1:3,i),Ra);
    rows = 3*i-2:3*i;
    L(rows,:) = [Ra,-eye(3)];
end
[U,S,V] = svd(C);
if S(1,1)-S(2,2) <= 1e-10*S(1,1) || rank(L) < 6
    error('Calibration poses provide insufficient rotational excitation for AX=YB.');
end
RxRaw = reshape(V(:,1),3,3);
sgn = sign(det(RxRaw));
Rx = projectRotation(sgn*RxRaw);
Ry = projectRotation(sgn*reshape(U(:,1),3,3));
for i = 1:N
    rhs(3*i-2:3*i) = Ry*B(1:3,4,i) - A(1:3,4,i);
end
t = L \ rhs;
X = [Rx,t(1:3); 0 0 0 1];
Y = [Ry,t(4:6); 0 0 0 1];
end

function R = projectRotation(H)
[U,~,V] = svd(H);
R = U*diag([1,1,sign(det(U*V'))])*V';
end
