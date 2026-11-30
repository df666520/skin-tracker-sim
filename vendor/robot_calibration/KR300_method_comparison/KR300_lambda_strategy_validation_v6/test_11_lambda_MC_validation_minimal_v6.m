%% test_11_lambda_MC_validation_minimal_v6.m
% -------------------------------------------------------------------------
% Monte-Carlo validation of lambda for X-conditional, Xi-conditional and
% bidirectional pose-selection criteria.
%
% IMPORTANT DESIGN:
%   - Full-D set is the common baseline for each N.
%   - Every conditional set starts from that SAME Full-D local optimum.
%   - The same noise realization is used for every strategy/lambda in one MC.
%   - omegaX is fixed here; this test isolates the effect of lambda.
%
% Run Test 10 first. Then edit lambdaList below if Test 10 suggests a narrower
% range. Defaults intentionally include values above 0.3 because the V5 result
% showed Xi-conditional was almost unchanged at lambda=0.3.
% -------------------------------------------------------------------------

clear; clc; close all;
thisDir=fileparts(mfilename('fullpath')); addpath(thisDir);

%% ----------------------------- User settings ----------------------------
quickMode = false;
NList = [10 20 30];
lambdaList = [0.10 0.30 0.60 1.00 2.00 4.00];
omegaX = 0.50;
sigmaTrans_mm = 0.2;
sigmaRot_deg  = 0.02;

if quickMode
    numMC = 5;
else
    numMC = 30;  % 30 for screening; 50-100 for final paper statistics
end

cfg=pose_selection_experiment_core_minimal_strategy_v6('default_config');
cfg.poseSelection.numCandidates=400;
cfg.poseSelection.maxSelected=max(NList);
cfg.poseSelection.exchange.maxPasses=20;
cfg.poseSelection.exchange.improvementTolerance=1e-10;
cfg.poseSelection.exchange.verbose=false;
cfg.runtime.verbosePreparation=true;
cfg.runtime.verboseSelection=false;
cfg.runtime.verboseSolver=false;

outDir=fullfile(thisDir,'results_lambda_MC_validation_minimal_v6');
if ~exist(outDir,'dir'); mkdir(outDir); end

fprintf('\n====================================================================\n');
fprintf('TEST 11 MINIMAL-V6: LAMBDA MONTE-CARLO VALIDATION\n');
fprintf('N values      : '); fprintf('%d ',NList); fprintf('\n');
fprintf('lambda values : '); fprintf('%.2g ',lambdaList); fprintf('\n');
fprintf('omegaX        : %.3f\n',omegaX);
fprintf('noise         : %.4f mm / %.4f deg\n',sigmaTrans_mm,sigmaRot_deg);
fprintf('MC runs       : %d\n',numMC);
fprintf('====================================================================\n');

setup=pose_selection_experiment_core_minimal_strategy_v6('prepare',cfg);
idxDseq=setup.selection.dopt.sequence;

strategyNames=["X-conditional","Xi-conditional","Bidirectional"];
criterionNames=["x_conditional","xi_conditional","bidirectional"];
nS=numel(strategyNames); nL=numel(lambdaList); nN=numel(NList);

%% ------------------ Deterministic selected sets -------------------------
idxDsets=cell(nN,1); obsDsets=cell(nN,1);
idxSets=cell(nN,nS,nL); obsSets=cell(nN,nS,nL); refSets=cell(nN,nS,nL);

selRows=nN*(1+nS*nL);
SelN=nan(selRows,1); SelStrategy=strings(selRows,1); SelLambda=nan(selRows,1);
PhiD=nan(selRows,1); PhiXCond=nan(selRows,1); PhiXiCond=nan(selRows,1);
DeltaPhiD=nan(selRows,1); DeltaPhiX=nan(selRows,1); DeltaPhiXi=nan(selRows,1);
NumSwaps=nan(selRows,1); NumChangedPoses=nan(selRows,1); Indices=strings(selRows,1);
sr=0;

for iN=1:nN
    N=NList(iN);
    greedySeed=idxDseq(1:N);
    refD=pose_selection_experiment_core_minimal_strategy_v6('exchange_refine', ...
        cfg,setup,greedySeed,'full_dopt',0,omegaX);
    idxD=refD.selectedIndices;
    obsD=pose_selection_experiment_core_minimal_strategy_v6('observability_strategy', ...
        cfg,setup,idxD,'full_dopt',0,omegaX);
    idxDsets{iN}=idxD; obsDsets{iN}=obsD;

    sr=sr+1; SelN(sr)=N; SelStrategy(sr)="Full D-opt"; SelLambda(sr)=0;
    PhiD(sr)=obsD.fullDScore; PhiXCond(sr)=obsD.phiXConditional; PhiXiCond(sr)=obsD.phiXiConditional;
    DeltaPhiD(sr)=0; DeltaPhiX(sr)=0; DeltaPhiXi(sr)=0;
    NumSwaps(sr)=refD.numAcceptedExchanges; NumChangedPoses(sr)=0; Indices(sr)=strjoin(string(idxD),' ');

    for is=1:nS
        crit=char(criterionNames(is));
        for il=1:nL
            lam=lambdaList(il);
            ref=pose_selection_experiment_core_minimal_strategy_v6('exchange_refine', ...
                cfg,setup,idxD,crit,lam,omegaX);
            idx=ref.selectedIndices;
            obs=pose_selection_experiment_core_minimal_strategy_v6('observability_strategy', ...
                cfg,setup,idx,crit,lam,omegaX);
            idxSets{iN,is,il}=idx; obsSets{iN,is,il}=obs; refSets{iN,is,il}=ref;

            sr=sr+1; SelN(sr)=N; SelStrategy(sr)=strategyNames(is); SelLambda(sr)=lam;
            PhiD(sr)=obs.fullDScore; PhiXCond(sr)=obs.phiXConditional; PhiXiCond(sr)=obs.phiXiConditional;
            DeltaPhiD(sr)=obs.fullDScore-obsD.fullDScore;
            DeltaPhiX(sr)=obs.phiXConditional-obsD.phiXConditional;
            DeltaPhiXi(sr)=obs.phiXiConditional-obsD.phiXiConditional;
            NumSwaps(sr)=ref.numAcceptedExchanges;
            NumChangedPoses(sr)=N-numel(intersect(idx,idxD));
            Indices(sr)=strjoin(string(idx),' ');
        end
    end
end

selectionTable=table(SelN,SelStrategy,SelLambda,PhiD,PhiXCond,PhiXiCond, ...
    DeltaPhiD,DeltaPhiX,DeltaPhiXi,NumSwaps,NumChangedPoses,Indices, ...
    'VariableNames',{'N','Strategy','Lambda','PhiD','PhiXCond','PhiXiCond', ...
    'DeltaPhiD','DeltaPhiX','DeltaPhiXi','NumSwaps','NumChangedPoses','Indices'});
writetable(selectionTable,fullfile(outDir,'selection_diagnostics.csv'));

%% ----------------------------- Monte Carlo ------------------------------
% Rows per MC and N: one Full-D + nS*nL conditional cases.
rows=numMC*nN*(1+nS*nL);
Ncol=nan(rows,1); Strategy=strings(rows,1); Lambda=nan(rows,1); MC=nan(rows,1);
MeanPos_mm=nan(rows,1); MaxPos_mm=nan(rows,1); MeanRot_deg=nan(rows,1); MaxRot_deg=nan(rows,1);
XTrans_mm=nan(rows,1); XRot_deg=nan(rows,1);
AxisPointMean_mm=nan(rows,1); AxisPointMax_mm=nan(rows,1);
AxisDirMean_deg=nan(rows,1); AxisDirMax_deg=nan(rows,1);
FinalRank=nan(rows,1); FinalCond=nan(rows,1); SolverFinite=false(rows,1); FullRank=false(rows,1);
ErrorMessage=strings(rows,1);
r=0; tStart=tic;

for mc=1:numMC
    % SAME noisy measurements for all N/strategy/lambda cases in this MC.
    Bmeas=pose_selection_experiment_core_minimal_strategy_v6('make_noisy_pool', ...
        cfg,setup,sigmaTrans_mm,sigmaRot_deg,1080000+mc);
    fprintf('MC %3d / %3d\n',mc,numMC);

    for iN=1:nN
        N=NList(iN);

        % Full-D baseline.
        r=r+1;
        [Ncol(r),Strategy(r),Lambda(r),MC(r)] = deal(N,"Full D-opt",0,mc);
        [MeanPos_mm(r),MaxPos_mm(r),MeanRot_deg(r),MaxRot_deg(r),XTrans_mm(r),XRot_deg(r), ...
            AxisPointMean_mm(r),AxisPointMax_mm(r),AxisDirMean_deg(r),AxisDirMax_deg(r), ...
            FinalRank(r),FinalCond(r),SolverFinite(r),FullRank(r),ErrorMessage(r)] = ...
            runOne(cfg,setup,idxDsets{iN},Bmeas);

        % Conditional strategies for every lambda.
        for is=1:nS
            for il=1:nL
                r=r+1;
                Ncol(r)=N; Strategy(r)=strategyNames(is); Lambda(r)=lambdaList(il); MC(r)=mc;
                [MeanPos_mm(r),MaxPos_mm(r),MeanRot_deg(r),MaxRot_deg(r),XTrans_mm(r),XRot_deg(r), ...
                    AxisPointMean_mm(r),AxisPointMax_mm(r),AxisDirMean_deg(r),AxisDirMax_deg(r), ...
                    FinalRank(r),FinalCond(r),SolverFinite(r),FullRank(r),ErrorMessage(r)] = ...
                    runOne(cfg,setup,idxSets{iN,is,il},Bmeas);
            end
        end
    end
end

rawTable=table(Ncol,Strategy,Lambda,MC,MeanPos_mm,MaxPos_mm,MeanRot_deg,MaxRot_deg, ...
    XTrans_mm,XRot_deg,AxisPointMean_mm,AxisPointMax_mm,AxisDirMean_deg,AxisDirMax_deg, ...
    FinalRank,FinalCond,SolverFinite,FullRank,ErrorMessage);
writetable(rawTable,fullfile(outDir,'raw_results.csv'));

summaryTable=buildSummary(rawTable,NList,strategyNames,lambdaList);
writetable(summaryTable,fullfile(outDir,'summary_results.csv'));

comparisonTable=addRelativeVsFullD(summaryTable,NList);
writetable(comparisonTable,fullfile(outDir,'comparison_vs_FullD.csv'));

fprintf('\nElapsed time: %.2f min\n',toc(tStart)/60);
fprintf('Saved: %s\n',outDir);
fprintf('Inspect selection_diagnostics.csv and comparison_vs_FullD.csv first.\n');

result.cfg=cfg; result.setup=setup; result.NList=NList; result.lambdaList=lambdaList;
result.omegaX=omegaX; result.numMC=numMC; result.selectionTable=selectionTable;
result.rawTable=rawTable; result.summaryTable=summaryTable; result.comparisonTable=comparisonTable;
save(fullfile(outDir,'lambda_MC_validation_minimal_v6.mat'),'result','-v7.3');

makeLambdaErrorPlots(summaryTable,NList,strategyNames,outDir);

%% ----------------------------- helpers ---------------------------------
function [meanP,maxP,meanR,maxR,xT,xR,apMean,apMax,adMean,adMax,frank,fcond,finiteFlag,fullRankFlag,msg] = runOne(cfg,setup,idx,Bmeas)
meanP=NaN; maxP=NaN; meanR=NaN; maxR=NaN; xT=NaN; xR=NaN;
apMean=NaN; apMax=NaN; adMean=NaN; adMax=NaN; frank=NaN; fcond=NaN;
finiteFlag=false; fullRankFlag=false; msg="";
try
    run=pose_selection_experiment_core_minimal_strategy_v6('calibrate',cfg,setup,idx,Bmeas);
    p=run.post;
    meanP=p.meanPosErr_mm; maxP=p.maxPosErr_mm; meanR=p.meanRotErr_deg; maxR=p.maxRotErr_deg;
    xT=p.XTransErr_mm; xR=p.XRotErr_deg;
    apMean=mean(p.axisPointErr_mm); apMax=max(p.axisPointErr_mm);
    adMean=mean(p.axisDirErr_deg); adMax=max(p.axisDirErr_deg);
    frank=run.history.finalRank; fcond=run.history.finalCondition;
    finiteFlag=all(isfinite([meanP,meanR,xT,xR,apMean,adMean]));
    fullRankFlag=(frank==cfg.parameterization.totalDim);
catch ME
    msg=string(ME.message);
end
end

function S=buildSummary(T,NList,strategyNames,lambdaList)
% Full-D has Lambda=0. Conditional rows are grouped by actual lambda.
maxRows=numel(NList)*(1+numel(strategyNames)*numel(lambdaList));
N=nan(maxRows,1); Strategy=strings(maxRows,1); Lambda=nan(maxRows,1);
NumFinite=nan(maxRows,1); FiniteRate=nan(maxRows,1); FullRankRate=nan(maxRows,1);
MeanPos_mean=nan(maxRows,1); MeanPos_std=nan(maxRows,1); MeanRot_mean=nan(maxRows,1); MeanRot_std=nan(maxRows,1);
XTrans_mean=nan(maxRows,1); XTrans_std=nan(maxRows,1); XRot_mean=nan(maxRows,1); XRot_std=nan(maxRows,1);
AxisPointMean_mean=nan(maxRows,1); AxisPointMean_std=nan(maxRows,1);
AxisDirMean_mean=nan(maxRows,1); AxisDirMean_std=nan(maxRows,1);
r=0;
for iN=1:numel(NList)
    % Full-D
    r=r+1; N(r)=NList(iN); Strategy(r)="Full D-opt"; Lambda(r)=0;
    m=T.N==N(r) & T.Strategy=="Full D-opt";
    [NumFinite(r),FiniteRate(r),FullRankRate(r),MeanPos_mean(r),MeanPos_std(r),MeanRot_mean(r),MeanRot_std(r), ...
        XTrans_mean(r),XTrans_std(r),XRot_mean(r),XRot_std(r),AxisPointMean_mean(r),AxisPointMean_std(r), ...
        AxisDirMean_mean(r),AxisDirMean_std(r)] = summarizeMask(T,m);

    for is=1:numel(strategyNames)
        for il=1:numel(lambdaList)
            r=r+1; N(r)=NList(iN); Strategy(r)=strategyNames(is); Lambda(r)=lambdaList(il);
            m=T.N==N(r) & T.Strategy==Strategy(r) & abs(T.Lambda-Lambda(r))<1e-12;
            [NumFinite(r),FiniteRate(r),FullRankRate(r),MeanPos_mean(r),MeanPos_std(r),MeanRot_mean(r),MeanRot_std(r), ...
                XTrans_mean(r),XTrans_std(r),XRot_mean(r),XRot_std(r),AxisPointMean_mean(r),AxisPointMean_std(r), ...
                AxisDirMean_mean(r),AxisDirMean_std(r)] = summarizeMask(T,m);
        end
    end
end
keep=1:r;
S=table(N(keep),Strategy(keep),Lambda(keep),NumFinite(keep),FiniteRate(keep),FullRankRate(keep), ...
    MeanPos_mean(keep),MeanPos_std(keep),MeanRot_mean(keep),MeanRot_std(keep), ...
    XTrans_mean(keep),XTrans_std(keep),XRot_mean(keep),XRot_std(keep), ...
    AxisPointMean_mean(keep),AxisPointMean_std(keep),AxisDirMean_mean(keep),AxisDirMean_std(keep), ...
    'VariableNames',{'N','Strategy','Lambda','NumFinite','FiniteRate','FullRankRate', ...
    'MeanPos_mean','MeanPos_std','MeanRot_mean','MeanRot_std','XTrans_mean','XTrans_std','XRot_mean','XRot_std', ...
    'AxisPointMean_mean','AxisPointMean_std','AxisDirMean_mean','AxisDirMean_std'});
end

function varargout=summarizeMask(T,m)
mf=m & T.SolverFinite;
vals={sum(mf),sum(mf)/max(sum(m),1),sum(m & T.FullRank)/max(sum(m),1), ...
    mean(T.MeanPos_mm(mf),'omitnan'),std(T.MeanPos_mm(mf),'omitnan'), ...
    mean(T.MeanRot_deg(mf),'omitnan'),std(T.MeanRot_deg(mf),'omitnan'), ...
    mean(T.XTrans_mm(mf),'omitnan'),std(T.XTrans_mm(mf),'omitnan'), ...
    mean(T.XRot_deg(mf),'omitnan'),std(T.XRot_deg(mf),'omitnan'), ...
    mean(T.AxisPointMean_mm(mf),'omitnan'),std(T.AxisPointMean_mm(mf),'omitnan'), ...
    mean(T.AxisDirMean_deg(mf),'omitnan'),std(T.AxisDirMean_deg(mf),'omitnan')};
varargout=vals;
end

function C=addRelativeVsFullD(S,NList)
C=S;
metrics={'MeanPos_mean','MeanRot_mean','XTrans_mean','XRot_mean','AxisPointMean_mean','AxisDirMean_mean'};
outNames={'PosChange_vs_FullD_pct','RotChange_vs_FullD_pct','XTransChange_vs_FullD_pct','XRotChange_vs_FullD_pct', ...
    'AxisPointChange_vs_FullD_pct','AxisDirChange_vs_FullD_pct'};
for k=1:numel(outNames), C.(outNames{k})=nan(height(C),1); end
for iN=1:numel(NList)
    b=find(C.N==NList(iN) & C.Strategy=="Full D-opt",1);
    idx=find(C.N==NList(iN));
    for k=1:numel(metrics)
        base=C.(metrics{k})(b);
        C.(outNames{k})(idx)=100*(C.(metrics{k})(idx)-base)/base;
    end
end
end

function makeLambdaErrorPlots(S,NList,strategyNames,outDir)
metricNames={'MeanPos_mean','XTrans_mean','AxisPointMean_mean','AxisDirMean_mean'};
ylabels={'Validation position error (mm)','Hand-eye translation error (mm)', ...
    'Mean axis-point error (mm)','Mean axis-direction error (deg)'};
for is=1:numel(strategyNames)
    s=strategyNames(is);
    fig=figure('Color','w','Position',[100 100 1200 850]);
    tl=tiledlayout(fig,2,2,'TileSpacing','compact','Padding','compact');
    for im=1:numel(metricNames)
        ax=nexttile(tl,im); hold(ax,'on');
        for iN=1:numel(NList)
            idx=S.Strategy==s & S.N==NList(iN);
            [x,ord]=sort(S.Lambda(idx)); y=S.(metricNames{im})(idx); y=y(ord);
            plot(ax,x,y,'o-','LineWidth',1.1,'MarkerSize',4,'DisplayName',sprintf('N=%d',NList(iN)));
        end
        grid(ax,'on'); box(ax,'on'); xlabel(ax,'lambda'); ylabel(ax,ylabels{im});
        legend(ax,'Location','best');
    end
    title(tl,char(s));
    base=regexprep(lower(char(s)),'[^a-z0-9]+','_');
    exportgraphics(fig,fullfile(outDir,[base '_errors_vs_lambda.png']),'Resolution',300);
    savefig(fig,fullfile(outDir,[base '_errors_vs_lambda.fig']));
end
end
