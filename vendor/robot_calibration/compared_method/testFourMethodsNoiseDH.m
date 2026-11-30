function [summary,trials,outDir] = testFourMethodsNoiseDH(noiseLevels,dhLevels,seeds)
% Paired factorial experiment on the KR300. Each level row is [mm, deg].
% noiseLevels: tracker translational / angular component standard deviations.
% dhLevels: a,d length / alpha,theta angle standard deviations per link.
% Example: [s,t,out] = testFourMethodsNoiseDH([0 0;.1 .01],[0 0;.5 .03],42:51);
% Display a specific condition with s(s.DHLength_mm==.5 & s.NoiseTrans_mm==.1,:)
% and open(fullfile(out,'validation_errors.png')) for the complete comparison.
% Each invocation replaces the previous tables and plot in outDir.
% Validation uses Euclidean distance between tracked origins (mm) and
% relative rotation angle (deg); mean/std summarize the per-seed means.
if nargin < 1 || isempty(noiseLevels)
    noiseLevels = [0 0;0.10 0.01;0.50 0.03];
end
if nargin < 2 || isempty(dhLevels)
    dhLevels = [0 0;0.15 0.008;0.50 0.03];
end
if nargin < 3 || isempty(seeds)
    seeds = 42:46;
end
for levels = {noiseLevels,dhLevels}
    x = levels{1};
    validateattributes(x,{'numeric'},{'real','finite','nonnegative','2d','ncols',2});
    assert(size(unique(x,'rows'),1)==size(x,1),'Duplicate levels.');
end
validateattributes(seeds,{'numeric'},{'vector','integer','nonnegative','<=',2^32-1});
assert(numel(unique(seeds))==numel(seeds),'Duplicate seeds.');
here = fileparts(mfilename('fullpath'));
root = fileparts(here);
addpath(fullfile(root,'KR300_method_comparison'),fullfile(root,'KR300_HTM_simulation_full','POE2DH'));
labels = ["handeye_only";"handeye_then_kinematics";"mdh_point_icoa_free_y";"poe_joint"];
parts = cell(numel(seeds),size(noiseLevels,1),size(dhLevels,1));
opts = struct('Mode','point_free_y');
for d = 1:size(dhLevels,1)
    scale = [deg2rad(dhLevels(d,2)),dhLevels(d,1)];
    for n = 1:size(noiseLevels,1)
        cfg.noise = struct('enable',any(noiseLevels(n,:)~=0), ...
            'sigmaTrans_mm',noiseLevels(n,1),'sigmaRot_deg',noiseLevels(n,2));
        for k = 1:numel(seeds)
            cfg.seed = seeds(k);
            % A separate generator decouples manufacturing errors from poses
            % and observations. Only their scale changes between DH levels.
            rs = RandStream('mrg32k3a','Seed',cfg.seed);
            cfg.simulatedMDHOffsets = randn(rs,6,4).*[scale,scale];
            c = runComparedMethods(cfg,false,opts);
            [found,idx] = ismember(labels,c.summary.Method);
            assert(all(found),'Missing calibration method.');
            t = c.summary(idx,{'Method','ValMeanPos_mm','ValMeanRot_deg'});
            t.Seed = repmat(cfg.seed,4,1);
            t.NoiseTrans_mm = repmat(noiseLevels(n,1),4,1);
            t.NoiseRot_deg = repmat(noiseLevels(n,2),4,1);
            t.DHLength_mm = repmat(dhLevels(d,1),4,1);
            t.DHAngle_deg = repmat(dhLevels(d,2),4,1);
            parts{k,n,d} = t;
        end
        fprintf('DH %g mm / %g deg, noise %g mm / %g deg: %d seeds complete.\n', ...
            dhLevels(d,:),noiseLevels(n,:),numel(seeds));
    end
end
trials = vertcat(parts{:});
trials.Method = categorical(trials.Method,labels,'Ordinal',true);
metrics = {'ValMeanPos_mm','ValMeanRot_deg'};
assert(all(isfinite(trials{:,metrics}),'all'),'Nonfinite validation result.');
summary = groupsummary(trials,{'DHLength_mm','DHAngle_deg','NoiseTrans_mm','NoiseRot_deg','Method'}, ...
    {'mean','std'},metrics);
assert(all(summary.GroupCount==numel(seeds)) && height(summary)==4*size(noiseLevels,1)*size(dhLevels,1));
outDir = fullfile(here,'results','four_methods_noise_dh');
if ~isfolder(outDir), mkdir(outDir); end
writetable(trials,fullfile(outDir,'trials.csv'));
writetable(summary,fullfile(outDir,'summary.csv'));
plotComparison(summary,noiseLevels,dhLevels,labels,fullfile(outDir,'validation_errors.png'));
end

function plotComparison(s,noise,dh,methods,path)
% One column per DH condition; each row shares its vertical scale.
fig = figure('Visible','off','Color','w','Position',[100 100 max(650,350*size(dh,1)) 640]);
cleanup = onCleanup(@() close(fig));
layout = tiledlayout(fig,2,size(dh,1),'TileSpacing','compact','Padding','compact');
fields = {'mean_ValMeanPos_mm','mean_ValMeanRot_deg'};
units = {'Mean point error (mm)','Mean rotation error (deg)'};
legendLabels = {'Hand-eye only','Hand-eye then kinematics','MDH + ICOA (free Y)','Joint PoE'};
markers = {'o','s','^','d'};
for row = 1:2
    ceiling = max(s.(fields{row}));
    for d = 1:size(dh,1)
        ax = nexttile(layout);
        hold(ax,'on');
        for j = 1:numel(methods)
            b = s(s.DHLength_mm==dh(d,1) & s.DHAngle_deg==dh(d,2) & string(s.Method)==methods(j),:);
            [~,idx] = ismember(noise,b{:,{'NoiseTrans_mm','NoiseRot_deg'}},'rows');
            plot(ax,1:size(noise,1),b.(fields{row})(idx), ...
                'Marker',markers{j},'LineWidth',1.5);
        end
        grid(ax,'on');
        ylim(ax,[0,max(ceiling*1.06,eps)]);
        xlim(ax,[0.8,size(noise,1)+0.2]);
        xticks(ax,1:size(noise,1));
        xticklabels(ax,compose('%g / %g',noise(:,1),noise(:,2)));
        if row==1
            title(ax,sprintf('DH SD: %g mm / %g deg',dh(d,:)));
        else
            xlabel(ax,'Noise SD (mm / deg)');
        end
        if d==1, ylabel(ax,units{row}); end
        if row==1 && d==1
            lg = legend(ax,legendLabels,'Orientation','horizontal');
            lg.Layout.Tile = 'south';
        end
    end
end
exportgraphics(fig,path,'Resolution',180);
end
