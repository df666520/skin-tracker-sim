function out = evaluateKR300ComparisonMethodOnDataset(methodResult, problem, q, Btrue)
%EVALUATEKR300COMPARISONMETHODONDATASET Evaluate one method on any pose set.

methodName = string(methodResult.method);

switch methodName
    case "proposed_joint_lm"
        out = evaluatePoECalibrationLocal(q, Btrue, ...
            methodResult.xi_est, methodResult.X_est, ...
            problem.xi_true, problem.X_true, problem.M_fixed, ...
            problem.Y_true, methodResult.Y_est);

    case "pan_lmi_sdp"
        out = evaluatePanLMIBaseline(q, Btrue, problem.xi_nom, ...
            problem.M_fixed, methodResult.X_est, methodResult.Y_est, ...
            problem.X_true, problem.Y_true);

    case {"htm_full","hybrid_lm_icoh","mdh_pose_icoa","mdh_point_icoa_free_y"}
        out = evaluateHTMCalibrationLocal(q, Btrue, ...
            methodResult.Q_est, methodResult.X_est, ...
            methodResult.htmModel, methodResult.Y_est, ...
            problem.X_true, problem.Y_true);

    otherwise
        error('Unsupported comparison method for dataset evaluation: %s', ...
            methodName);
end
end

function out = evaluatePoECalibrationLocal( ...
    q, Btrue, xiEst, XEst, xiTrue, XTrue, M, Ytrue, Yused)
N = size(q,1);
Bpred = generateMeasurementsLocal(q, xiEst, M, XEst, Yused);

posErr = zeros(N,1);
rotErr = zeros(N,1);
for i = 1:N
    Terr = rightDivideMatrixLocal(Btrue(:,:,i), Bpred(:,:,i));
    posErr(i) = norm(Terr(1:3,4));
    rotErr(i) = rotationAngleDegLocal(Terr(1:3,1:3));
end

TXerr = XTrue \ XEst;
TYerr = Ytrue \ Yused;
out = commonEvaluationFields(posErr, rotErr, TXerr, TYerr);

out.axisDirErr_deg = zeros(6,1);
out.axisPointErr_mm = zeros(6,1);
for k = 1:6
    ve = xiEst(1:3,k);
    weRaw = xiEst(4:6,k);
    vt = xiTrue(1:3,k);
    wtRaw = xiTrue(4:6,k);

    we = weRaw / norm(weRaw);
    wt = wtRaw / norm(wtRaw);
    c = min(1, max(-1, dot(we, wt)));
    out.axisDirErr_deg(k) = acos(c) * 180/pi;

    pe = cross(we, ve) / (norm(we)^2);
    pt = cross(wt, vt) / (norm(wt)^2);
    out.axisPointErr_mm(k) = norm(pe - pt);
end
out.meanAxisDirErr_deg = mean(out.axisDirErr_deg);
out.meanAxisPointErr_mm = mean(out.axisPointErr_mm);
end

function out = evaluateHTMCalibrationLocal( ...
    q, Btrue, Qest, Xest, htm, Yused, Xtrue, Ytrue)
N = size(q,1);
posErr = zeros(N,1);
rotErr = zeros(N,1);
Bpred = zeros(4,4,N);

for i = 1:N
    Bpred(:,:,i) = predictHTMSampleLocal(q(i,:), Qest, Xest, htm, Yused);
    Terr = rightDivideMatrixLocal(Btrue(:,:,i), Bpred(:,:,i));
    posErr(i) = norm(Terr(1:3,4));
    rotErr(i) = rotationAngleDegLocal(Terr(1:3,1:3));
end

TXerr = Xtrue \ Xest;
TYerr = Ytrue \ Yused;
out = commonEvaluationFields(posErr, rotErr, TXerr, TYerr);
out.Bpred = Bpred;
out.meanObservedPointErr_mm = mean(vecnorm(Btrue(1:3,4,:)-Bpred(1:3,4,:),2,1),'all');
out.meanAxisDirErr_deg = NaN;
out.meanAxisPointErr_mm = NaN;
end

function out = commonEvaluationFields(posErr, rotErr, TXerr, TYerr)
out.posErr_mm = posErr;
out.rotErr_deg = rotErr;
out.meanPosErr_mm = mean(posErr);
out.maxPosErr_mm = max(posErr);
out.meanRotErr_deg = mean(rotErr);
out.maxRotErr_deg = max(rotErr);
out.XTransErr_mm = norm(TXerr(1:3,4));
out.XRotErr_deg = rotationAngleDegLocal(TXerr(1:3,1:3));
out.YTransErr_mm = norm(TYerr(1:3,4));
out.YRotErr_deg = rotationAngleDegLocal(TYerr(1:3,1:3));
end

function B = generateMeasurementsLocal(q, xi, M, X, Y)
N = size(q,1);
B = zeros(4,4,N);
for i = 1:N
    A = eye(4);
    for k = 1:size(xi,2)
        A = A * ExpSE3_vw_local(xi(:,k) * q(i,k));
    end
    A = A * M;
    B(:,:,i) = Y \ (A * X);
end
end

function B = predictHTMSampleLocal(qi, Q, X, htm, Y)
A = htm.Hbase;
for k = 1:size(Q,1)
    qrow = Q(k,:);
    qrow(3) = qrow(3) + qi(k);
    A = A * extendedDHTransformLocal(qrow);
end
A = A * htm.Htool;
B = Y \ (A * X);
end

function T = extendedDHTransformLocal(qr)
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
end

function T = ExpSE3_vw_local(xi)
xi = xi(:);
rho = xi(1:3);
phi = xi(4:6);
theta = norm(phi);
W = hat3local(phi);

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

function W = hat3local(a)
a = a(:);
W = [0,-a(3),a(2); a(3),0,-a(1); -a(2),a(1),0];
end

function a = rotationAngleDegLocal(R)
c = (trace(R)-1)/2;
c = min(1, max(-1, c));
a = acos(c) * 180/pi;
end

function C = rightDivideMatrixLocal(A, B)
C = (B' \ A')';
end
