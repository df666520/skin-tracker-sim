
clc;

cfg = makeDefaultJointHandeyeConfig();
cfg.seed = 42;
cfg.verbose = false;
cfg.checkJacobian = false;
cfg.makePlots = false;
cfg.saveResults = false;
cfg.noise.enable = false;
cfg.solver.mode = "none";

% 测试时关闭默认关节轴随机扰动
cfg.axisPointStd_mm = 0;
cfg.axisDirectionStd_deg = 0;

% 情况1：不施加MDH扰动
cfg.simulatedMDHOffsets = zeros(6,4);

r0 = runJointHandeyeCase( ...
    cfg, [], @estimateNominalAXYB);

% 情况2：施加MDH几何参数扰动
rs = RandStream('mrg32k3a','Seed',42);

sdCols = [deg2rad(0.03), 0.5, ...
          deg2rad(0.03), 0.5];

cfg.simulatedMDHOffsets = ...
    randn(rs,6,4).*sdCols;

r1 = runJointHandeyeCase( ...
    cfg, [], @estimateNominalAXYB);

% 比较真实测量数据
dB = norm(r1.Bcal_true(:)-r0.Bcal_true(:));

% 比较PoE初始参数
dXi0 = norm(r1.xi_initial-r0.xi_initial,'fro');

% 比较PoE真实参数（若该字段有定义）
dXiTrue = norm(r1.xi_true-r0.xi_true,'fro');

% 比较固定的零位变换
dM = norm(r1.M_fixed-r0.M_fixed,'fro');

fprintf('True measurement difference: %.6e\n',dB);
fprintf('Initial PoE twist difference: %.6e\n',dXi0);
fprintf('True PoE twist difference:    %.6e\n',dXiTrue);
fprintf('Fixed M difference:           %.6e\n',dM);
