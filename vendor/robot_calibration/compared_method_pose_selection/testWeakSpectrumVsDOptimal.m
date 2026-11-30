function [summary,trials,outDir,methodTrials] = testWeakSpectrumVsDOptimal(opt)
%TESTWEAKSPECTRUMVSDOPTIMAL Paired KR300 calibration pose-selection benchmark.
%
% Six methods (all use the same per-seed candidate pool + calibration noise):
%   Random, DOptGreedy, DOptExchange, ProposedWeighted,
%   ProposedUnweighted, WeakSpectrum.
%
% DOptExchange and WeakSpectrum use the same length/noise weighting,
% column normalization and D-optimal seed; thus their difference isolates
% the weak-direction objective (NOT merely the exchange-search budget).
%
% Outputs (saved independently of previous experiments):
%   paired_trials.csv : 1 row per (seed,N), side-by-side metrics and indices
%   summary.csv       : mean and std per N for all the major metrics
%   method_trials.csv : long-format per-method diagnostics
%   spectrum.csv      : 30 sorted eigenvalues per run (long format)
%   experiment.mat    : all data/configurations
%   validation_errors.png, spectral_diagnostics.png
%
% Smoke example:
% [S,T,out] = testWeakSpectrumVsDOptimal(Seeds=42,NumCandidates=50, ...
%               NumSelected=10,MaxPasses=2,ShowFigure=false);
%
% IMPORTANT: the existing runJointHandeyeCase pre-initializes X,Y from
% ALL candidate measurements before selecting N poses. This behavior is
% shared across methods and UNCHANGED by this patch; do not claim that
% the entire calibration used only N physical measurements.

arguments
    opt.Seeds (1,:) double {mustBeInteger,mustBeNonnegative} = 42:51
    opt.NumCandidates (1,1) double {mustBeInteger,mustBePositive} = 100
    opt.NumSelected (1,:) double {mustBeInteger,mustBePositive} = [10 20 30 40 50]
    opt.Noise (1,2) double {mustBeFinite,mustBeNonnegative} = [0.1 0.01]
    opt.Weighting (1,1) string {mustBeMember(opt.Weighting, ...
        ["length","noise","identity"])} = "length"
    opt.ColumnNormalize (1,1) logical = true
    opt.Regularization (1,1) double {mustBePositive,mustBeFinite} = 1e-8
    opt.MinRetainedDGeomMean (1,1) double {mustBePositive,mustBeFinite} = 0.98
    opt.WeakObjective (1,1) string {mustBeMember(opt.WeakObjective, ...
        ["min_eig","tail_harmonic"])} = "min_eig"
    opt.WeakTailCount (1,1) double {mustBeInteger,mustBePositive} = 3
    opt.MaxPasses (1,1) double {mustBeInteger,mustBeNonnegative} = 15
    opt.ImprovementTolerance (1,1) double {mustBeFinite,mustBeNonnegative} = 1e-10
    opt.ConditionalLambda (1,1) double {mustBeFinite,mustBeNonnegative} = 0.1
    opt.ShowFigure (1,1) logical = true
    opt.Verbose (1,1) logical = false
    opt.OutputFolder (1,1) string = "weak_spectrum_dopt_comparison"
end

assert(~isempty(opt.Seeds) && numel(unique(opt.Seeds))==numel(opt.Seeds), ...
    'Seeds must be nonempty and unique.');
assert(all(opt.Seeds<=2^32-1) && all(opt.NumSelected<=opt.NumCandidates), ...
    'Invalid seed or sample count.');
assert(~isempty(opt.NumSelected) && numel(unique(opt.NumSelected))==numel(opt.NumSelected), ...
    'NumSelected must be nonempty and unique.');
assert(opt.MinRetainedDGeomMean<=1,'MinRetainedDGeomMean must be in (0,1].');
if opt.Weighting=="noise" && any(opt.Noise<=0)
    error('Weighting="noise" requires both noise standard deviations to be positive.');
end
assert(all(strlength(opt.OutputFolder)>0),'OutputFolder must not be empty.');

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
addpath(here,fullfile(root,'compared_method'), ...
    fullfile(root,'KR300_joint_handeye_simulation'), ...
    fullfile(root,'KR300_method_comparison','KR300_lambda_strategy_validation_v6'));

cfg = makeDefaultJointHandeyeConfig();
cfg.solver.mode = "joint_minimal_revolute";
cfg.numCalibrationSamples = opt.NumCandidates;
cfg.verbose = false;
cfg.checkJacobian = false;
cfg.keepFinalJacobian = false;
cfg.makePlots = false;
cfg.saveResults = false;
cfg.noise.enable = any(opt.Noise>0);
cfg.noise.sigmaTrans_mm = opt.Noise(1);
cfg.noise.sigmaRot_deg = opt.Noise(2);

specs = struct( ...
    'name',{'Random','DOptGreedy','DOptExchange', ...
            'ProposedWeighted','ProposedUnweighted','WeakSpectrum'}, ...
    'mode',{'random','d_opt_greedy','d_opt_exchange', ...
            'conditional','conditional','weak_spectrum'}, ...
    'weight',{'length','length','length','length','identity','length'});
for m = 1:numel(specs)
    if ~strcmp(specs(m).name,'ProposedUnweighted')
        specs(m).weight = char(opt.Weighting);
    end
end
methodNames = {specs.name};
nMethods = numel(specs);
nCases = numel(opt.Seeds)*numel(opt.NumSelected);
pairedRows = cell(nCases,1);
methodRows = cell(nCases*nMethods,1);
spectrumRows = cell(nCases*nMethods,1);
selections = cell(numel(opt.Seeds),numel(opt.NumSelected),nMethods);
caseId = 0;
recordId = 0;

for k = 1:numel(opt.NumSelected)
    n = opt.NumSelected(k);
    for j = 1:numel(opt.Seeds)
        seed = opt.Seeds(j);
        caseId = caseId+1;
        paired = struct('NumSelected',n,'Seed',seed);
        baseline = struct();
        stream = RandStream('mrg32k3a','Seed',seed);
        order = randperm(stream,opt.NumCandidates);
        randomIdx = order(1:n);

        for m = 1:nMethods
            spec = specs(m);
            run = runJointHandeyeCase(cfg,seed,@estimateNominalAXYB, ...
                @(J) selectWeakSpectrumPoseSet(J,n, ...
                    Mode=string(spec.mode),Weighting=string(spec.weight), ...
                    CharacteristicLength=cfg.characteristicLength, ...
                    NoiseTranslationStd_mm=max(opt.Noise(1),1e-12), ...
                    NoiseRotationStd_deg=max(opt.Noise(2),1e-12), ...
                    ColumnNormalize=opt.ColumnNormalize, ...
                    Regularization=opt.Regularization, ...
                    MinRetainedDGeomMean=opt.MinRetainedDGeomMean, ...
                    WeakObjective=opt.WeakObjective,WeakTailCount=opt.WeakTailCount, ...
                    MaxPasses=opt.MaxPasses, ...
                    ImprovementTolerance=opt.ImprovementTolerance, ...
                    ConditionalLambda=opt.ConditionalLambda, ...
                    RandomIndices=randomIdx,RandomSeed=seed, ...
                    Verbose=opt.Verbose));

            if m==1
                baseline = run;
            else
                assert(isequal(baseline.X_initial,run.X_initial) && ...
                       isequal(baseline.Y_used,run.Y_used) && ...
                       isequal(baseline.qVal,run.qVal) && ...
                       isequal(baseline.Bval_true,run.Bval_true), ...
                    'Different initial conditions or validation data across methods.');
            end

            sel = run.selection;
            selections{j,k,m} = sel;
            recordId = recordId+1;
            name = spec.name;
            ids = string(mat2str(sel.selectedIndices));
            pos = run.post.meanObservedPointErr_mm;
            rot = run.post.meanRotErr_deg;
            xTrans = run.post.XTransErr_mm;
            xRot = run.post.XRotErr_deg;
            dscore = sel.dScore;
            minEig = sel.minEigenvalue;

            paired.([name 'Pos_mm']) = pos;
            paired.([name 'Rot_deg']) = rot;
            paired.([name 'XTrans_mm']) = xTrans;
            paired.([name 'XRot_deg']) = xRot;
            paired.([name 'DScore']) = dscore;
            paired.([name 'MinEig']) = minEig;
            paired.([name 'Rank']) = sel.informationRank;
            paired.([name 'IDs']) = ids;

            row = struct('NumSelected',n,'Seed',seed, ...
                'Method',string(name),'Weighting',sel.weighting, ...
                'Pos_mm',pos,'Rot_deg',rot, ...
                'XTrans_mm',xTrans,'XRot_deg',xRot, ...
                'DScore',dscore,'MinEig',minEig, ...
                'MinSingularValue',sel.minSingularValue, ...
                'ConditionJ',sel.jacobianCondition, ...
                'Rank',sel.informationRank,'ParameterDim',sel.nParameters, ...
                'WeakScore',sel.weakScore, ...
                'DRetention',sel.dRetentionRatio, ...
                'NumSwaps',sel.numAcceptedExchanges, ...
                'NumDOptSwaps',sel.numDOptExchanges, ...
                'NumWeakSwaps',sel.numWeakExchanges, ...
                'SelectionTime_sec',sel.selectionTime_sec, ...
                'SelectedIDs',ids);
            methodRows{recordId} = struct2table(row);
            spectrumRows{recordId} = table( ...
                repmat(n,sel.nParameters,1), ...
                repmat(seed,sel.nParameters,1), ...
                repmat(string(name),sel.nParameters,1), ...
                (1:sel.nParameters)',sel.eigenvalues(:), ...
                sqrt(sel.eigenvalues(:)), ...
                'VariableNames',{'NumSelected','Seed','Method', ...
                   'EigenIndexAscending','InformationEigenvalue','JacobianSingularValue'});
        end
        paired.WeakMinusDOptPos_mm = ...
            paired.WeakSpectrumPos_mm - paired.DOptExchangePos_mm;
        paired.WeakMinusDOptRot_deg = ...
            paired.WeakSpectrumRot_deg - paired.DOptExchangeRot_deg;
        paired.WeakMinusDOptXTrans_mm = ...
            paired.WeakSpectrumXTrans_mm - paired.DOptExchangeXTrans_mm;
        paired.WeakMinusDOptXRot_deg = ...
            paired.WeakSpectrumXRot_deg - paired.DOptExchangeXRot_deg;
        pairedRows{caseId} = struct2table(paired);
        if opt.Verbose
            fprintf('N %d | seed %d | weak E %.4g vs D-exchange %.4g\n', ...
                n,seed,paired.WeakSpectrumMinEig,paired.DOptExchangeMinEig);
        end
    end
    fprintf('Finished N=%d: %d seeds, %d methods each.\n', ...
        n,numel(opt.Seeds),nMethods);
end
trials = vertcat(pairedRows{:});
methodTrials = vertcat(methodRows{:});
spectrum = vertcat(spectrumRows{:});

metrics = {};
for m = 1:nMethods
    name = methodNames{m};
    metrics = [metrics, ...
        {[name 'Pos_mm'],[name 'Rot_deg'],[name 'XTrans_mm'], ...
         [name 'XRot_deg'],[name 'DScore'],[name 'MinEig']}]; %#ok<AGROW>
end
metrics = [metrics, {'WeakMinusDOptPos_mm','WeakMinusDOptRot_deg', ...
                     'WeakMinusDOptXTrans_mm','WeakMinusDOptXRot_deg'}];
summary = groupsummary(trials,'NumSelected',{'mean','std'},metrics);

outDir = fullfile(here,'results',char(opt.OutputFolder));
if ~isfolder(outDir), mkdir(outDir); end
writetable(trials,fullfile(outDir,'paired_trials.csv'));
writetable(summary,fullfile(outDir,'summary.csv'));
writetable(methodTrials,fullfile(outDir,'method_trials.csv'));
writetable(spectrum,fullfile(outDir,'spectrum.csv'));
save(fullfile(outDir,'experiment.mat'),'summary','trials','methodTrials', ...
    'spectrum','selections','opt','cfg','specs','-v7.3');

% The figures are intentionally only a visualization of saved raw data.
fig1 = figure('Name','Weak-spectrum vs D-optimal','NumberTitle','off', ...
    'Visible','off','Color','white','Position',[80 80 1050 430]);
tiledlayout(fig1,1,2);
for pane = 1:2
    ax=nexttile;
    hold(ax,'on');
    for m=1:nMethods
        name=methodNames{m};
        if pane==1, suffix='Pos_mm'; else, suffix='Rot_deg'; end
        mu=summary.(['mean_' name suffix]);
        sd=summary.(['std_' name suffix]);
        errorbar(ax,summary.NumSelected,mu,sd,'-o','DisplayName',name);
    end
    grid(ax,'on');xlabel(ax,'Number of selected poses');
    if pane==1
        ylabel(ax,'Validation position error (mm)');
    else
        ylabel(ax,'Validation rotation error (deg)');
    end
    legend(ax,'Location','best','Interpreter','none');
end
exportgraphics(fig1,fullfile(outDir,'validation_errors.png'),'Resolution',170);

fig2=figure('Name','Information matrix spectrum diagnostics', ...
    'NumberTitle','off','Visible','off','Color','white', ...
    'Position',[90 90 1050 430]);
tiledlayout(fig2,1,2);
for pane=1:2
    ax=nexttile;hold(ax,'on');
    for m=1:nMethods
        name=methodNames{m};
        if pane==1, suffix='MinEig'; else, suffix='DScore'; end
        mu=summary.(['mean_' name suffix]);
        plot(ax,summary.NumSelected,mu,'-o','DisplayName',name);
    end
    grid(ax,'on');xlabel(ax,'Number of selected poses');
    if pane==1
        ylabel(ax,'Minimum information eigenvalue');
    else
        ylabel(ax,'Normalized regularized D-optimal score');
    end
    legend(ax,'Location','best','Interpreter','none');
end
exportgraphics(fig2,fullfile(outDir,'spectral_diagnostics.png'),'Resolution',170);
if opt.ShowFigure
    fig1.Visible='on';fig2.Visible='on';
    drawnow;
else
    close(fig1);close(fig2);
end
fprintf('Results saved to: %s\n',outDir);
end
