function [summary,trials,outDir] = testSelectionWeightAblation(opt)
% Eq. (35) ablation. Both groups use identical AX=YB initialization and
% weighted Lie-PoE LM. Only selection uses either diag(1/L,1/L,1/L,1,1,1)
% or I6, with translation expressed in mm and rotation in radians.
% The result figure stays open by default. Use ShowFigure=false for batch runs.
% With Baseline="conditional", the default compares weighted/unweighted
% proposed selection. With Baseline="d_optimal", the default compares
% weighted proposed, unweighted proposed, unweighted D-optimal, and random
% on matched data. UseWeighting=true/false retains legacy single-variant runs.
arguments
    opt.Seeds (1,:) double {mustBeInteger,mustBeNonnegative} = 42:51
    opt.NumCandidates (1,1) double {mustBeInteger,mustBePositive} = 100
    opt.NumSelected (1,:) double {mustBeInteger,mustBePositive} = [10 20 30 40 50]
    opt.Noise (1,2) double {mustBeFinite,mustBeNonnegative} = [0.1 0.01]
    opt.Lambda (1,1) double {mustBeFinite,mustBeNonnegative} = 0.1
    opt.Baseline (1,1) string {mustBeMember(opt.Baseline,["conditional","d_optimal"])} = "conditional"
    opt.ShowFigure (1,1) logical = true
    opt.UseWeighting (1,:) logical = logical.empty(1,0)
end
assert(numel(opt.UseWeighting)<=1,'UseWeighting must be true or false.');
assert(~isempty(opt.Seeds) && all(opt.Seeds<=2^32-1) && numel(unique(opt.Seeds))==numel(opt.Seeds));
assert(~isempty(opt.NumSelected) && all(opt.NumSelected<=opt.NumCandidates) && ...
    numel(unique(opt.NumSelected))==numel(opt.NumSelected));
here = fileparts(mfilename('fullpath'));
root = fileparts(here);
addpath(fullfile(root,'compared_method'),fullfile(root,'KR300_joint_handeye_simulation'), ...
    fullfile(root,'KR300_method_comparison','KR300_lambda_strategy_validation_v6'));
cfg = makeDefaultJointHandeyeConfig();
cfg.solver.mode = "joint_minimal_revolute";
cfg.numCalibrationSamples = opt.NumCandidates;
cfg.verbose = false;
cfg.checkJacobian = false;
cfg.keepFinalJacobian = false;
cfg.noise.enable = any(opt.Noise>0);
cfg.noise.sigmaTrans_mm = opt.Noise(1);
cfg.noise.sigmaRot_deg = opt.Noise(2);
design = pose_selection_experiment_core_minimal_strategy_v6('default_config');
W = diag([ones(1,3)/cfg.characteristicLength,ones(1,3)]);
traditional = opt.Baseline == "d_optimal";
fourWay = traditional && isempty(opt.UseWeighting);
singleVariant = ~traditional && ~isempty(opt.UseWeighting);
weighted = isempty(opt.UseWeighting) || opt.UseWeighting;
variantName = 'Weighted conditional';
if ~weighted
    W = eye(6);
    variantName = 'Unweighted conditional';
end
rows = cell(numel(opt.Seeds),numel(opt.NumSelected));
for k = 1:numel(opt.NumSelected)
    n = opt.NumSelected(k);
    for j = 1:numel(opt.Seeds)
        seed = opt.Seeds(j);
        if fourWay
            % Four paired arms: only the POSE-SELECTION weight changes.
            % All four calls use identical robot, candidate pool, measured
            % poses, AX=YB initialization, validation set, and weighted LM.
            fitWeighted = runJointHandeyeCase(cfg,seed,@estimateNominalAXYB, ...
                @(J) choosePoses(J,diag([ones(1,3)/cfg.characteristicLength,ones(1,3)]), ...
                    n,opt.Lambda,design,false));
            fitUnweighted = runJointHandeyeCase(cfg,seed,@estimateNominalAXYB, ...
                @(J) choosePoses(J,eye(6),n,opt.Lambda,design,false));
            fitDOpt = runJointHandeyeCase(cfg,seed,@estimateNominalAXYB, ...
                @(J) choosePoses(J,eye(6),n,opt.Lambda,design,true));
            stream = RandStream('mrg32k3a','Seed',seed);
            order = randperm(stream,opt.NumCandidates);
            randomIDs = order(1:n);
            fitRandom = runJointHandeyeCase(cfg,seed,@estimateNominalAXYB, ...
                @(~) struct('selectedIndices',randomIDs));
            sharedWU = checkPair(fitWeighted,fitUnweighted);
            sharedWD = checkPair(fitWeighted,fitDOpt);
            sharedUD = checkPair(fitUnweighted,fitDOpt);
            checkPair(fitWeighted,fitRandom);
            checkPair(fitUnweighted,fitRandom);
            checkPair(fitDOpt,fitRandom);
            row = struct( ...
                'NumSelected',n,'Seed',seed, ...
                'SharedWeightedUnweighted',sharedWU, ...
                'SharedWeightedDOpt',sharedWD, ...
                'SharedUnweightedDOpt',sharedUD, ...
                'ProposedWeightedPos_mm',fitWeighted.post.meanObservedPointErr_mm, ...
                'ProposedUnweightedPos_mm',fitUnweighted.post.meanObservedPointErr_mm, ...
                'DOptPos_mm',fitDOpt.post.meanObservedPointErr_mm, ...
                'RandomPos_mm',fitRandom.post.meanObservedPointErr_mm, ...
                'ProposedWeightedRot_deg',fitWeighted.post.meanRotErr_deg, ...
                'ProposedUnweightedRot_deg',fitUnweighted.post.meanRotErr_deg, ...
                'DOptRot_deg',fitDOpt.post.meanRotErr_deg, ...
                'RandomRot_deg',fitRandom.post.meanRotErr_deg, ...
                'ProposedWeightedIDs',string(mat2str(fitWeighted.selection.selectedIndices)), ...
                'ProposedUnweightedIDs',string(mat2str(fitUnweighted.selection.selectedIndices)), ...
                'DOptIDs',string(mat2str(fitDOpt.selection.selectedIndices)), ...
                'RandomIDs',string(mat2str(randomIDs)));
            rows{j,k} = struct2table(row);
            continue;
        end
        a = runJointHandeyeCase(cfg,seed,@estimateNominalAXYB, ...
            @(J) choosePoses(J,W,n,opt.Lambda,design,false));
        if singleVariant
            rows{j,k} = table(n,seed,a.post.meanObservedPointErr_mm,a.post.meanRotErr_deg, ...
                string(mat2str(a.selection.selectedIndices)), ...
                'VariableNames',{'NumSelected','Seed','ProposedPos_mm','ProposedRot_deg','ProposedIDs'});
            continue;
        end
        b = runJointHandeyeCase(cfg,seed,@estimateNominalAXYB, ...
            @(J) choosePoses(J,eye(6),n,opt.Lambda,design,traditional));
        ia = a.selection.selectedIndices;
        ib = b.selection.selectedIndices;
        row = struct('NumSelected',n,'Seed',seed,'SharedPoses',checkPair(a,b), ...
            'WeightedPos_mm',a.post.meanObservedPointErr_mm,'IdentityPos_mm',b.post.meanObservedPointErr_mm, ...
            'WeightedRot_deg',a.post.meanRotErr_deg,'IdentityRot_deg',b.post.meanRotErr_deg, ...
            'WeightedIDs',string(mat2str(ia)),'IdentityIDs',string(mat2str(ib)));
        if traditional
            % Separate RNG from pose generation and observation noise. Prefixes
            % of one permutation give nested uniform subsets for each seed.
            stream = RandStream('mrg32k3a','Seed',seed);
            order = randperm(stream,opt.NumCandidates);
            idx = order(1:n);
            randomFit = runJointHandeyeCase(cfg,seed,@estimateNominalAXYB, ...
                @(~) struct('selectedIndices',idx));
            checkPair(a,randomFit);
            checkPair(b,randomFit);
            row.RandomPos_mm = randomFit.post.meanObservedPointErr_mm;
            row.RandomRot_deg = randomFit.post.meanRotErr_deg;
            row.RandomIDs = string(mat2str(idx));
        end
        rows{j,k} = struct2table(row);
    end
    fprintf('Finished %d selected poses, %d paired trials.\n',n,numel(opt.Seeds));
end
trials = vertcat(rows{:});
if fourWay
    % Paired differences: positive means weighted proposed has LOWER error.
    trials.DeltaUnweightedMinusWeightedPos_mm = ...
        trials.ProposedUnweightedPos_mm-trials.ProposedWeightedPos_mm;
    trials.DeltaUnweightedMinusWeightedRot_deg = ...
        trials.ProposedUnweightedRot_deg-trials.ProposedWeightedRot_deg;
    trials.DeltaDOptMinusWeightedPos_mm = ...
        trials.DOptPos_mm-trials.ProposedWeightedPos_mm;
    trials.DeltaDOptMinusWeightedRot_deg = ...
        trials.DOptRot_deg-trials.ProposedWeightedRot_deg;
elseif ~singleVariant
    trials.DeltaPos_mm = trials.IdentityPos_mm-trials.WeightedPos_mm;
    trials.DeltaRot_deg = trials.IdentityRot_deg-trials.WeightedRot_deg;
end
metrics = {'SharedPoses','WeightedPos_mm','IdentityPos_mm','WeightedRot_deg','IdentityRot_deg','DeltaPos_mm','DeltaRot_deg'};
folder = 'weight_ablation';
legendNames = {'Length-scaled','Identity'};
if fourWay
    % Separate output folder: never overwrite historical three-arm results.
    folder = 'conditional_dopt_random_fourway';
    legendNames = {'Proposed (weighted)','Proposed (unweighted)', ...
        'D-optimal (unweighted)','Uniform random'};
    metrics = {'SharedWeightedUnweighted','SharedWeightedDOpt', ...
        'SharedUnweightedDOpt','ProposedWeightedPos_mm', ...
        'ProposedUnweightedPos_mm','DOptPos_mm','RandomPos_mm', ...
        'ProposedWeightedRot_deg','ProposedUnweightedRot_deg', ...
        'DOptRot_deg','RandomRot_deg', ...
        'DeltaUnweightedMinusWeightedPos_mm', ...
        'DeltaUnweightedMinusWeightedRot_deg', ...
        'DeltaDOptMinusWeightedPos_mm','DeltaDOptMinusWeightedRot_deg'};
elseif singleVariant
    folder = 'conditional_weighted';
    if ~weighted, folder = 'conditional_unweighted'; end
    legendNames = {variantName};
    metrics = {'ProposedPos_mm','ProposedRot_deg'};
elseif traditional
    folder = 'conditional_dopt_random';
    if ~weighted, folder = 'conditional_dopt_random_unweighted'; end
    legendNames = {variantName,'Unweighted D-optimal','Uniform random'};
    names = {'ProposedPos_mm','DOptPos_mm','ProposedRot_deg','DOptRot_deg'};
    trials = renamevars(trials,[metrics(2:5),{'WeightedIDs','IdentityIDs'}], ...
        [names,{'ProposedIDs','DOptIDs'}]);
    metrics(2:5) = names;
    metrics = [metrics,{'RandomPos_mm','RandomRot_deg'}];
end
assert(all(isfinite(trials{:,metrics}),'all'));
summary = groupsummary(trials,'NumSelected',{'mean','std'},metrics);
if ~fourWay && (singleVariant || traditional)
    trials.UseWeighting = repmat(weighted,height(trials),1);
    summary.UseWeighting = repmat(weighted,height(summary),1);
end
outDir = fullfile(here,'results',folder);
if ~isfolder(outDir), mkdir(outDir); end
writetable(summary,fullfile(outDir,'summary.csv'));
writetable(trials,fullfile(outDir,'paired_trials.csv'));
selectionWeights = struct('proposedWeighted', ...
    diag([ones(1,3)/cfg.characteristicLength,ones(1,3)]), ...
    'proposedUnweighted',eye(6),'dOptimal',eye(6));
save(fullfile(outDir,'experiment.mat'), ...
    'summary','trials','opt','cfg','design','W','selectionWeights');
if fourWay
    figureName = 'Pose selection: weighted/unweighted proposed, D-optimal and random';
elseif singleVariant
    figureName = ['Pose selection: ' variantName];
elseif traditional
    figureName = ['Pose selection: ' variantName ', D-optimal and random'];
else
    figureName = 'Pose selection: weighted and unweighted';
end
fig = figure('Name',figureName,'NumberTitle','off','Visible','off', ...
    'Color','white','Position',[80 80 1080 430]);
if ~opt.ShowFigure
    cleanup = onCleanup(@() close(fig));
end
layout = tiledlayout(fig,1,2);
for pane = 1:2
    ax = nexttile(layout);
    if pane == 1
        lab = 'Mean validation point error (mm)';
    else
        lab = 'Mean validation rotation error (deg)';
    end
    if fourWay
        if pane == 1
            plotted = {'ProposedWeightedPos_mm','ProposedUnweightedPos_mm', ...
                'DOptPos_mm','RandomPos_mm'};
        else
            plotted = {'ProposedWeightedRot_deg','ProposedUnweightedRot_deg', ...
                'DOptRot_deg','RandomRot_deg'};
        end
        vals = summary{:,strcat('mean_',plotted)};
    elseif singleVariant
        vals = summary.(['mean_' metrics{pane}]);
    else
        vals = summary{:,strcat('mean_',metrics(2*pane:2*pane+1))};
        if traditional
            randomFields = {'mean_RandomPos_mm','mean_RandomRot_deg'};
            vals(:,3) = summary.(randomFields{pane});
        end
    end
    bar(ax,categorical(string(summary.NumSelected),string(summary.NumSelected)),vals);
    xlabel(ax,'Selected poses'); ylabel(ax,lab); grid(ax,'on');
    legend(ax,legendNames,'Location','best');
end
exportgraphics(fig,fullfile(outDir,'validation_errors.png'),'Resolution',180);
if opt.ShowFigure
    fig.Visible = 'on';
    figure(fig);
    drawnow;
end
end

function count = checkPair(a,b)
assert(isequal(a.X_initial,b.X_initial) && isequal(a.Y_used,b.Y_used) && ...
    isequal(a.qVal,b.qVal) && isequal(a.Bval_true,b.Bval_true));
[shared,ka,kb] = intersect(a.selection.selectedIndices,b.selection.selectedIndices);
assert(isequal(a.qCal(ka,:),b.qCal(kb,:)) && isequal(a.Bcal_meas(:,:,ka),b.Bcal_meas(:,:,kb)));
count = numel(shared);
end

function selection = choosePoses(J,W,n,lambda,design,greedyOnly)
Jbar = pagemtimes(W,J);
Hinc = pagemtimes(Jbar,'transpose',Jbar,'none');
% Same trace-based ridge rule in both arms, as in Eqs. (38)-(40).
epsilon = design.poseSelection.regularization*max(trace(sum(Hinc,3))/size(J,2),eps);
if greedyOnly
    selection = pose_selection_experiment_core_minimal_strategy_v6( ...
        'greedy_dopt_from_increments',Hinc,epsilon,n,design);
else
    selection = pose_selection_experiment_core_minimal_strategy_v6( ...
        'select_from_increments',Hinc,epsilon,n,lambda,design);
end
end
