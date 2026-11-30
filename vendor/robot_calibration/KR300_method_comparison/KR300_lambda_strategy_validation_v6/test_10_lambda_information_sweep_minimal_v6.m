%% test_10_lambda_information_sweep_minimal_v6.m
% -------------------------------------------------------------------------
% Fast deterministic sweep of lambda for three conditional pose-selection
% criteria in the 30-D minimal-revolute simultaneous calibration model.
%
% Criteria:
%   X-conditional  : Phi_D + lambda * Phi_{X|xi}
%   Xi-conditional : Phi_D + lambda * Phi_{xi|X}
%   Bidirectional  : Phi_D + lambda * [omegaX*Phi_{X|xi}
%                         + (1-omegaX)*Phi_{xi|X}]
%
% Every conditional search starts from the SAME exchange-refined Full-D set
% for the same N. Therefore changes are caused by the criterion/lambda only.
%
% Run this first. It is much faster than Monte Carlo and reveals whether
% lambda=0.3 is too weak/strong and where the information trade-off changes.
% -------------------------------------------------------------------------

clear; clc; close all;
thisDir = fileparts(mfilename('fullpath')); addpath(thisDir);

%% ----------------------------- User settings ----------------------------
NList = [8 10 15 20 30];
lambdaList = [0 0.05 0.10 0.20 0.30 0.50 0.80 1.00 1.50 2.00 3.00 5.00];
omegaX = 0.50;  % fixed equal group weight for bidirectional test

cfg = pose_selection_experiment_core_minimal_strategy_v6('default_config');
cfg.poseSelection.numCandidates = 400;
cfg.poseSelection.maxSelected = max(NList);
cfg.poseSelection.exchange.maxPasses = 20;
cfg.poseSelection.exchange.improvementTolerance = 1e-10;
cfg.poseSelection.exchange.verbose = false;
cfg.runtime.verbosePreparation = true;
cfg.runtime.verboseSelection = false;
cfg.runtime.verboseSolver = false;

outDir = fullfile(thisDir,'results_lambda_information_sweep_minimal_v6');
if ~exist(outDir,'dir'); mkdir(outDir); end

fprintf('\n====================================================================\n');
fprintf('TEST 10 MINIMAL-V6: DETERMINISTIC LAMBDA INFORMATION SWEEP\n');
fprintf('N values     : '); fprintf('%d ',NList); fprintf('\n');
fprintf('lambda values: '); fprintf('%.2g ',lambdaList); fprintf('\n');
fprintf('omegaX       : %.3f\n',omegaX);
fprintf('====================================================================\n');

%% Fixed robot realization / candidate pool / normalization
setup = pose_selection_experiment_core_minimal_strategy_v6('prepare',cfg);
idxDseq = setup.selection.dopt.sequence;

strategyNames = ["X-conditional","Xi-conditional","Bidirectional"];
criterionNames = ["x_conditional","xi_conditional","bidirectional"];

% Preallocate generously: one Full-D row + 3*nLambda rows for each N.
rows = numel(NList) * (1 + numel(strategyNames)*numel(lambdaList));
Ncol = nan(rows,1); Strategy = strings(rows,1); Criterion = strings(rows,1);
Lambda = nan(rows,1); OmegaX = nan(rows,1);
PhiD = nan(rows,1); PhiXCond = nan(rows,1); PhiXiCond = nan(rows,1);
DeltaPhiD = nan(rows,1); DeltaPhiX = nan(rows,1); DeltaPhiXi = nan(rows,1);
RhoCoupling = nan(rows,1); ObsCond = nan(rows,1); Rank = nan(rows,1);
StrategyScore = nan(rows,1); NumSwaps = nan(rows,1);
NumChangedPoses = nan(rows,1); JaccardVsFullD = nan(rows,1); Indices = strings(rows,1);
r = 0;

for iN = 1:numel(NList)
    N = NList(iN);

    % Full-D baseline: greedy prefix + 1-for-1 Full-D exchange refinement.
    greedySeed = idxDseq(1:N);
    refD = pose_selection_experiment_core_minimal_strategy_v6('exchange_refine', ...
        cfg,setup,greedySeed,'full_dopt',0,omegaX);
    idxD = refD.selectedIndices;
    obsD = pose_selection_experiment_core_minimal_strategy_v6('observability_strategy', ...
        cfg,setup,idxD,'full_dopt',0,omegaX);

    r=r+1;
    Ncol(r)=N; Strategy(r)="Full D-opt"; Criterion(r)="full_dopt";
    Lambda(r)=0; OmegaX(r)=omegaX;
    PhiD(r)=obsD.fullDScore; PhiXCond(r)=obsD.phiXConditional; PhiXiCond(r)=obsD.phiXiConditional;
    DeltaPhiD(r)=0; DeltaPhiX(r)=0; DeltaPhiXi(r)=0;
    RhoCoupling(r)=obsD.rhoCoupling; ObsCond(r)=obsD.condition; Rank(r)=obsD.rank;
    StrategyScore(r)=obsD.strategyScore; NumSwaps(r)=refD.numAcceptedExchanges;
    NumChangedPoses(r)=0; JaccardVsFullD(r)=1;
    Indices(r)=strjoin(string(idxD),' ');

    fprintf('\nN=%d | Full-D: PhiD=%.6f, PhiX=%.6f, PhiXi=%.6f\n', ...
        N,obsD.fullDScore,obsD.phiXConditional,obsD.phiXiConditional);

    for is = 1:numel(strategyNames)
        crit = char(criterionNames(is));
        for il = 1:numel(lambdaList)
            lam = lambdaList(il);

            ref = pose_selection_experiment_core_minimal_strategy_v6('exchange_refine', ...
                cfg,setup,idxD,crit,lam,omegaX);
            idx = ref.selectedIndices;
            obs = pose_selection_experiment_core_minimal_strategy_v6('observability_strategy', ...
                cfg,setup,idx,crit,lam,omegaX);

            r=r+1;
            Ncol(r)=N; Strategy(r)=strategyNames(is); Criterion(r)=criterionNames(is);
            Lambda(r)=lam; OmegaX(r)=omegaX;
            PhiD(r)=obs.fullDScore; PhiXCond(r)=obs.phiXConditional; PhiXiCond(r)=obs.phiXiConditional;
            DeltaPhiD(r)=obs.fullDScore-obsD.fullDScore;
            DeltaPhiX(r)=obs.phiXConditional-obsD.phiXConditional;
            DeltaPhiXi(r)=obs.phiXiConditional-obsD.phiXiConditional;
            RhoCoupling(r)=obs.rhoCoupling; ObsCond(r)=obs.condition; Rank(r)=obs.rank;
            StrategyScore(r)=obs.strategyScore; NumSwaps(r)=ref.numAcceptedExchanges;
            common = numel(intersect(idx,idxD));
            NumChangedPoses(r)=N-common;
            JaccardVsFullD(r)=common/numel(union(idx,idxD));
            Indices(r)=strjoin(string(idx),' ');
        end
    end
end

% Trim in case settings change.
keep = 1:r;
T = table(Ncol(keep),Strategy(keep),Criterion(keep),Lambda(keep),OmegaX(keep), ...
    PhiD(keep),PhiXCond(keep),PhiXiCond(keep),DeltaPhiD(keep),DeltaPhiX(keep),DeltaPhiXi(keep), ...
    RhoCoupling(keep),ObsCond(keep),Rank(keep),StrategyScore(keep),NumSwaps(keep), ...
    NumChangedPoses(keep),JaccardVsFullD(keep),Indices(keep), ...
    'VariableNames',{'N','Strategy','Criterion','Lambda','OmegaX','PhiD','PhiXCond','PhiXiCond', ...
    'DeltaPhiD','DeltaPhiX','DeltaPhiXi','RhoCoupling','ObsCond','Rank','StrategyScore', ...
    'NumSwaps','NumChangedPoses','JaccardVsFullD','Indices'});

% Flag non-dominated lambda choices within each N and strategy using the three
% information objectives (larger PhiD, PhiXCond, PhiXiCond are all better).
T.Pareto = false(height(T),1);
for iN=1:numel(NList)
    for is=1:numel(strategyNames)
        idxRows = find(T.N==NList(iN) & T.Strategy==strategyNames(is));
        T.Pareto(idxRows) = localPareto3(T.PhiD(idxRows),T.PhiXCond(idxRows),T.PhiXiCond(idxRows));
    end
end

writetable(T,fullfile(outDir,'lambda_information_sweep.csv'));
writetable(T(T.Pareto,:),fullfile(outDir,'lambda_information_pareto.csv'));

fprintf('\nSaved: %s\n',outDir);
fprintf('Inspect lambda_information_sweep.csv and lambda_information_pareto.csv first.\n');

result.cfg=cfg; result.setup=setup; result.NList=NList; result.lambdaList=lambdaList;
result.omegaX=omegaX; result.table=T;
save(fullfile(outDir,'lambda_information_sweep_minimal_v6.mat'),'result','-v7.3');

%% Simple diagnostic plots: information changes vs lambda for each N.
makeInfoPlots(T,NList,strategyNames,outDir);

function flag = localPareto3(a,b,c)
n=numel(a); flag=true(n,1);
for i=1:n
    for j=1:n
        if i==j, continue; end
        noWorse = a(j)>=a(i) && b(j)>=b(i) && c(j)>=c(i);
        strictly = a(j)>a(i) || b(j)>b(i) || c(j)>c(i);
        if noWorse && strictly
            flag(i)=false; break;
        end
    end
end
end

function makeInfoPlots(T,NList,strategyNames,outDir)
for is=1:numel(strategyNames)
    s=strategyNames(is);
    fig=figure('Color','w','Position',[100 100 1200 850]);
    tl=tiledlayout(fig,3,1,'TileSpacing','compact','Padding','compact');
    names={'DeltaPhiD','DeltaPhiX','DeltaPhiXi'};
    ylabels={'Delta Phi_D','Delta Phi_{X|xi}','Delta Phi_{xi|X}'};
    for ip=1:3
        ax=nexttile(tl,ip); hold(ax,'on');
        for iN=1:numel(NList)
            idx=T.Strategy==s & T.N==NList(iN);
            [x,ord]=sort(T.Lambda(idx)); y=T.(names{ip})(idx); y=y(ord);
            plot(ax,x,y,'o-','LineWidth',1.1,'MarkerSize',4,'DisplayName',sprintf('N=%d',NList(iN)));
        end
        yline(ax,0,'--'); grid(ax,'on'); box(ax,'on');
        xlabel(ax,'lambda'); ylabel(ax,ylabels{ip});
        legend(ax,'Location','best');
    end
    title(tl,char(s));
    base=regexprep(lower(char(s)),'[^a-z0-9]+','_');
    exportgraphics(fig,fullfile(outDir,[base '_information_vs_lambda.png']),'Resolution',300);
    savefig(fig,fullfile(outDir,[base '_information_vs_lambda.fig']));
end
end
