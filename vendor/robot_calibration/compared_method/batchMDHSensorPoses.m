function [C,Q,X] = batchMDHSensorPoses(z,q,h,X0)
Q = h.Q0;
Q(:,1:4) = Q(:,1:4)+reshape(z(1:24),4,6)'.*[0.001 1 0.001 1];
X = X0*localRigidCorrection(z(25:30));
C = h.Hbase;
% Batch evaluation of modified DH Eq. (2) at every observed q.
for j = 1:6
    th = reshape(q(:,j)+Q(j,3),1,1,[]);
    c = cos(th); s = sin(th);
    ca = cos(Q(j,1)); sa = sin(Q(j,1)); d = Q(j,4);
    T = repmat([0 0 0 Q(j,2);0 0 -sa -sa*d;0 0 ca ca*d;0 0 0 1],1,1,size(q,1));
    T(1,1,:) = c; T(1,2,:) = -s;
    T(2,1,:) = ca*s; T(2,2,:) = ca*c;
    T(3,1,:) = sa*s; T(3,2,:) = sa*c;
    C = pagemtimes(C,T);
end
C = pagemtimes(C,h.Htool*X);
end

