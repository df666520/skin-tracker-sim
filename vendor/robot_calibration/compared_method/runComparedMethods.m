function comparison = runComparedMethods(cfg,writeReport,icoaOptions)
% Compare hand-eye, sequential and simultaneous PoE calibration on one seed.
% Optional partial cfg follows makeDefaultJointHandeyeConfig.
if nargin < 1
    cfg = struct();
end
if nargin < 2
    writeReport = true;
end
here = fileparts(mfilename('fullpath'));
addpath(fullfile(fileparts(here),'KR300_joint_handeye_simulation'));
cfg.verbose = false;
cfg.checkJacobian = false;
cfg.makePlots = false;
cfg.saveResults = false;
cfg.keepFinalJacobian = false;
methods = ["handeye_only"; "handeye_then_kinematics"; "poe_joint"];
modes = ["none"; "kinematic_minimal_revolute"; "joint_minimal_revolute"];
summary = table(methods,'VariableNames',{'Method'});
for k = 1:numel(methods)
    cfg.solver.mode = modes(k);
    % runJointHandeyeCase resets the RNG before generating each dataset.
    r = runJointHandeyeCase(cfg,[],@estimateNominalAXYB);
    if k == 1
        reference = r;
    else
        assert(isequal(r.qCal,reference.qCal) && ...
            isequal(r.Bcal_meas,reference.Bcal_meas) && ...
            isequal(r.qVal,reference.qVal) && isequal(r.Bval_true,reference.Bval_true) && ...
            isequal(r.X_initial,reference.X_initial) && isequal(r.Y_used,reference.Y_used));
    end
    comparison.(methods(k)) = r;
    summary.ValMeanPos_mm(k) = r.post.meanPosErr_mm;
    summary.ValMeanRot_deg(k) = r.post.meanRotErr_deg;
    summary.XTrans_mm(k) = r.post.XTransErr_mm;
    summary.XRot_deg(k) = r.post.XRotErr_deg;
    summary.YTrans_mm(k) = r.post.YTransErr_mm;
    summary.YRot_deg(k) = r.post.YRotErr_deg;
    summary.MeanAxisPoint_mm(k) = r.post.meanAxisPointErr_mm;
    summary.MeanAxisDir_deg(k) = r.post.meanAxisDirErr_deg;
end
withICOA = nargin >= 3;
if withICOA
    args = namedargs2cell(icoaOptions);
    fit = runPoseICOACase(reference,args{:});
    comparison.(fit.method) = fit;
    summary = summary(:,{'Method','ValMeanPos_mm','ValMeanRot_deg'});
    summary(end+1,:) = {fit.method,fit.eval.meanPosErr_mm,fit.eval.meanRotErr_deg};
    reportFolder = 'with_pose_icoa';
    if fit.options.Mode == "point_free_y"
        for k = 1:numel(methods)
            summary.ValMeanPos_mm(k) = comparison.(methods(k)).post.meanObservedPointErr_mm;
        end
        summary.ValMeanPos_mm(end) = fit.eval.meanObservedPointErr_mm;
        reportFolder = 'with_point_icoa_free_y';
    end
end
comparison.summary = summary;
if ~writeReport
    return;
end
disp(summary);
out = fullfile(here,'results');
if withICOA
    out = fullfile(out,reportFolder);
end
if ~isfolder(out)
    mkdir(out);
end
writetable(summary,fullfile(out,'comparison.csv'));
save(fullfile(out,'comparison.mat'),'comparison');
end
