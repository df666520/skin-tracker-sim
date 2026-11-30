function T = localRigidCorrection(u)
% Local translation in mm followed by ZYX Euler rotation (inputs in mrad).
rx = u(4)*0.001; ry = u(5)*0.001; rz = u(6)*0.001;
Rx = [1 0 0; 0 cos(rx) -sin(rx); 0 sin(rx) cos(rx)];
Ry = [cos(ry) 0 sin(ry);0 1 0;-sin(ry) 0 cos(ry)];
Rz = [cos(rz) -sin(rz) 0;sin(rz) cos(rz) 0;0 0 1];
T = [Rz*Ry*Rx,u(1:3)';0 0 0 1];
end
