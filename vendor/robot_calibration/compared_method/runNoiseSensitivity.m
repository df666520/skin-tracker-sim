function [summary,trials] = runNoiseSensitivity(noiseLevels,seeds,icoaOptions)
% Rows of noiseLevels are [sigmaTrans_mm, sigmaRot_deg] for calibration B.
% Each seed draws one robot and one calibration/validation split shared
% across levels. Nonzero levels scale the same standard normal draws.
if nargin < 1 || isempty(noiseLevels)
    noiseLevels = [0 0; 0.02 0.002; 0.1 0.01; 0.5 0.03; 1 0.05];
end
if nargin < 2 || isempty(seeds)
    seeds = 42:51;
end
validateattributes(noiseLevels,{'numeric'},{'real','finite','nonnegative','2d','ncols',2});
validateattributes(seeds,{'numeric'},{'real','vector','integer','nonnegative','<=',2^32-1});
assert(numel(unique(seeds)) == numel(seeds),'Repeated seeds duplicate trials.');
assert(size(unique(noiseLevels,'rows'),1) == size(noiseLevels,1),'Duplicate noise levels.');
parts = cell(size(noiseLevels,1),numel(seeds));
options = {};
labels = {'Hand-eye only','Hand-eye then kinematics','Joint PoE'};
if nargin >= 3
    options = {icoaOptions};
    labels{end+1} = 'MDH + pose ICOA';
    reportFolder = 'with_pose_icoa';
    if isfield(icoaOptions,'Mode') && string(icoaOptions.Mode) == "point_free_y"
        labels{end} = 'MDH + point ICOA (free Y)';
        reportFolder = 'with_point_icoa_free_y';
    end
end
for level = 1:size(noiseLevels,1)
    cfg.noise.enable = any(noiseLevels(level,:) > 0);
    cfg.noise.sigmaTrans_mm = noiseLevels(level,1);
    cfg.noise.sigmaRot_deg = noiseLevels(level,2);
    for rep = 1:numel(seeds)
        cfg.seed = seeds(rep);
        c = runComparedMethods(cfg,false,options{:});
        t = c.summary(:,{'Method','ValMeanPos_mm','ValMeanRot_deg'});
        t.Seed = repmat(cfg.seed,height(t),1);
        t.SigmaTrans_mm = repmat(cfg.noise.sigmaTrans_mm,height(t),1);
        t.SigmaRot_deg = repmat(cfg.noise.sigmaRot_deg,height(t),1);
        parts{level,rep} = t;
    end
    fprintf('Completed level %d/%d (%g mm, %g deg), %d paired runs.\n', ...
        level,size(noiseLevels,1),noiseLevels(level,:),numel(seeds));
end
trials = vertcat(parts{:});
metrics = {'ValMeanPos_mm','ValMeanRot_deg'};
assert(all(isfinite(trials{:,metrics}),'all'),'Nonfinite validation error.');
summary = groupsummary(trials,{'SigmaTrans_mm','SigmaRot_deg','Method'},{'mean','std'},metrics);
assert(all(summary.GroupCount == numel(seeds)) && height(summary) == numel(labels)*size(noiseLevels,1));
out = fullfile(fileparts(mfilename('fullpath')),'results','noise_sensitivity');
if ~isempty(options)
    out = fullfile(out,reportFolder);
end
if ~isfolder(out)
    mkdir(out);
end
writetable(summary,fullfile(out,'summary.csv'));
writetable(trials,fullfile(out,'trials.csv'));

fig = figure('Visible','off','Color','white','Position',[100,100,1150,440]);
cleanup = onCleanup(@() close(fig));
layout = tiledlayout(fig,1,2);
methods = unique(trials.Method,'stable');
axisLabels = {'Mean validation position error (mm)','Mean validation rotation error (deg)'};
for j = 1:2
    ax = nexttile(layout);
    hold(ax,'on');
    for k = 1:numel(methods)
        s = summary(summary.Method == methods(k),:);
        [~,idx] = ismember(noiseLevels,s{:,{'SigmaTrans_mm','SigmaRot_deg'}},'rows');
        plot(ax,1:numel(idx),s.(['mean_' metrics{j}])(idx),'-o','LineWidth',1.5);
    end
    xticks(ax,1:size(noiseLevels,1));
    xticklabels(ax,compose('%g / %g',noiseLevels(:,1),noiseLevels(:,2)));
    xlabel(ax,'Calibration noise SD (mm / deg)');
    ylabel(ax,axisLabels{j});
    grid(ax,'on');
    legend(ax,labels,'Location','best');
end
exportgraphics(fig,fullfile(out,'validation_errors.png'),'Resolution',180);
end
