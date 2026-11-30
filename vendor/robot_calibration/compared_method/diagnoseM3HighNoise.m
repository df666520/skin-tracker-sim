function diagTable = diagnoseM3HighNoise(seeds,budgets,outDir)
% DIAGNOSEM3HIGHNOISE Compare ICOA training fit vs held-out performance.
% Requires the full original MATLAB project and compared_method code.
%
% Example:
%   addpath('compared_method');
%   diagnoseM3HighNoise(42:46,[40 200;80 500]);
%
% First budget uses the current baseline (40 population, 200 iterations).
% The second tests whether a larger search budget changes validation error.
% Fixed calibration noise is [1 mm, 0.05 deg].
if nargin<1 || isempty(seeds),seeds=42:46;end
if nargin<2 || isempty(budgets),budgets=[40 200;80 500];end
if nargin<3 || isempty(outDir)
    outDir=fullfile(fileparts(mfilename('fullpath')),'results','diagnose_m3_high_noise');
end
here=fileparts(mfilename('fullpath'));
root=fileparts(here);
addpath(here,fullfile(root,'KR300_joint_handeye_simulation'), ...
    fullfile(root,'KR300_method_comparison'), ...
    fullfile(root,'KR300_HTM_simulation_full','POE2DH'));
assert(exist('runComparedMethods','file')==2,'Missing runComparedMethods.m.');

n=length(seeds)*size(budgets,1);
seedCol=zeros(n,1);popCol=zeros(n,1);iterCol=zeros(n,1);
initRMSE=zeros(n,1);trainRMSE=zeros(n,1);valPos=zeros(n,1);valOri=zeros(n,1);
idx=0;
for b=1:size(budgets,1)
    opts=struct('Mode','point_free_y','Population',budgets(b,1), ...
        'Iterations',budgets(b,2),'Radius',2);
    for k=1:length(seeds)
        cfg=struct();
        cfg.seed=seeds(k);
        cfg.noise=struct('enable',true,'sigmaTrans_mm',1.0,'sigmaRot_deg',0.05);
        c=runComparedMethods(cfg,false,opts);
        f=c.mdh_point_icoa_free_y;
        ix=find(string(c.summary.Method)=="mdh_point_icoa_free_y",1);
        idx=idx+1;
        seedCol(idx)=seeds(k);
        popCol(idx)=opts.Population;
        iterCol(idx)=opts.Iterations;
        initRMSE(idx)=sqrt(max(f.bestFitness(1),0));
        trainRMSE(idx)=sqrt(max(f.bestFitness(end),0));
        valPos(idx)=c.summary.ValMeanPos_mm(ix);
        valOri(idx)=c.summary.ValMeanRot_deg(ix);
    end
end

diagTable=table(seedCol,popCol,iterCol,initRMSE,trainRMSE,valPos,valOri, ...
    'VariableNames',{'Seed','Population','Iterations','InitialTrainRMSE_mm', ...
    'FinalTrainRMSE_mm','ValidationMeanPos_mm','ValidationMeanOri_deg'});
diagTable.GeneralizationGap_mm=diagTable.ValidationMeanPos_mm-diagTable.FinalTrainRMSE_mm;
if ~isfolder(outDir),mkdir(outDir);end
writetable(diagTable,fullfile(outDir,'M3_high_noise_budget_diagnostic.csv'));

disp(groupsummary(diagTable,{'Population','Iterations'},{'mean','std'}, ...
    {'FinalTrainRMSE_mm','ValidationMeanPos_mm','ValidationMeanOri_deg'}));
end
