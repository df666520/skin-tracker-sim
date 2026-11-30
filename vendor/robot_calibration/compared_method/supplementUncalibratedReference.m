function supplementUncalibratedReference()
% Reproduce each recorded hand-eye-only trial before adding its unfitted reference.
here = fileparts(mfilename('fullpath'));
root = fileparts(here);
addpath(here,fullfile(root,'KR300_joint_handeye_simulation'), ...
    fullfile(root,'KR300_method_comparison'),fullfile(root,'KR300_HTM_simulation_full','POE2DH'));
folders = {fullfile(here,'results','noise_sensitivity','with_point_icoa_free_y'), ...
    fullfile(here,'results','four_methods_noise_dh')};
for j = 1:numel(folders)
    original = readtable(fullfile(folders{j},'trials.csv'),'TextType','string');
    t = original(original.Method=="handeye_only",:);
    hasDH = ismember('DHLength_mm',t.Properties.VariableNames);
    for i = 1:height(t)
        cfg = makeDefaultJointHandeyeConfig();
        cfg.verbose = false;
        cfg.checkJacobian = false;
        cfg.solver.mode = "none";
        cfg.seed = t.Seed(i);
        if hasDH
            scale = [deg2rad(t.DHAngle_deg(i)),t.DHLength_mm(i)];
            stream = RandStream('mrg32k3a','Seed',cfg.seed);
            cfg.simulatedMDHOffsets = randn(stream,6,4).*[scale,scale];
            noise = [t.NoiseTrans_mm(i),t.NoiseRot_deg(i)];
        else
            noise = [t.SigmaTrans_mm(i),t.SigmaRot_deg(i)];
        end
        cfg.noise.enable = any(noise~=0);
        cfg.noise.sigmaTrans_mm = noise(1);
        cfg.noise.sigmaRot_deg = noise(2);
        calibrated = runJointHandeyeCase(cfg,[],@estimateNominalAXYB);
        assert(abs(calibrated.post.meanObservedPointErr_mm-t.ValMeanPos_mm(i))<1e-6);
        assert(abs(calibrated.post.meanRotErr_deg-t.ValMeanRot_deg(i))<3e-6);
        reference = runJointHandeyeCase(cfg);
        assert(isequal(reference.qVal,calibrated.qVal) && ...
            isequal(reference.Bval_true,calibrated.Bval_true));
        t.Method(i) = "uncalibrated";
        t.ValMeanPos_mm(i) = reference.post.meanObservedPointErr_mm;
        t.ValMeanRot_deg(i) = reference.post.meanRotErr_deg;
    end
    writetable(t,fullfile(folders{j},'uncalibrated_trials.csv'));
end
end
