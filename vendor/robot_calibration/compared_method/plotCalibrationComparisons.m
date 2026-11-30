function plotCalibrationComparisons(noiseCsv,geometryCsv,outDir)
% PLOTCALIBRATIONCOMPARISONS
% Plot mean +/- between-seed SD for noise and geometric sensitivity.
% Can plot CURRENT supplied results, or new results generated with
% testFiveMethodsNoiseDH_Extended.m.
%
% Example: 
%   base = 'compared_method/results';
%   noise = fullfile(base,'noise_sensitivity','with_point_icoa_free_y','trials.csv');
%   geo   = fullfile(base,'four_methods_noise_dh','trials.csv');
%   plotCalibrationComparisons(noise,geo,fullfile(base,'paper_figures'));
%
% If legacy trials.csv lacks M0, the companion uncalibrated_trials.csv
% in the same folder will be read and concatenated automatically.
% The geometry plot uses measurement noise 0.10 mm / 0.01 deg.

if nargin < 1 || isempty(noiseCsv)
    error('Provide noise-sensitivity trials.csv.');
end
if nargin < 2 || isempty(geometryCsv)
    error('Provide geometric-perturbation trials.csv.');
end
if nargin < 3 || isempty(outDir)
    outDir = fullfile(fileparts(geometryCsv),'paper_figures');
end
if ~isfolder(outDir), mkdir(outDir); end
noise = loadTrialsWithM0(noiseCsv);
geo = loadTrialsWithM0(geometryCsv);

key = ["uncalibrated","handeye_only","handeye_then_kinematics", ...
       "mdh_point_icoa_free_y","poe_joint"];
label = { 'M0: Uncalibrated','M1: Hand-eye only', ...
          'M2: Sequential','M3: MDH-ICOA','M4: Proposed'};
markers = {'o','s','^','d','p'};
colors = lines(numel(key));
fields = {'ValMeanPos_mm','ValMeanRot_deg'};
yLabels = {'Mean position error (mm)','Mean orientation error (deg)'};

% ---- Fig. 1: all available measurement noise levels ----
noise = addUnifiedNoiseFields(noise);
levels = sortrows(unique(noise{:,{'NoiseTrans_mm','NoiseRot_deg'}},'rows'),1);
fig = figure('Color','w','Position',[100 100 1220 460]);
layout = tiledlayout(fig,1,2,'TileSpacing','compact','Padding','compact');
for metric = 1:2
    ax = nexttile(layout);hold(ax,'on');
    for j = 1:numel(key)
        [mu,sd] = aggregateByLevels(noise,key(j),levels,fields{metric},'noise');
        errorbar(ax,1:size(levels,1),mu,sd, ...
            '-','Marker',markers{j},'Color',colors(j,:), ...
            'LineWidth',1.4,'MarkerSize',6,'CapSize',5);
    end
    grid(ax,'on');box(ax,'on');
    xlim(ax,[0.75,size(levels,1)+0.25]);
    xticks(ax,1:size(levels,1));
    xticklabels(ax,compose('%g / %g',levels(:,1),levels(:,2)));
    xlabel(ax,'Measurement noise SD (mm / deg)');
    ylabel(ax,yLabels{metric});
    set(ax,'FontName','Times New Roman','FontSize',10);
end
lg=legend(ax,label,'Orientation','horizontal','FontSize',9);
lg.Layout.Tile = 'south';
exportgraphics(fig,fullfile(outDir,'Fig_noise_sensitivity.png'),'Resolution',300);
% exportgraphics(fig,fullfile(outDir,'Fig_noise_sensitivity.svg'),'ContentType','vector');

set(fig, 'Renderer', 'painters');
print(fig, fullfile(outDir, 'Fig_noise_sensitivity.svg'), ...
    '-dsvg', '-painters');


close(fig);

% ---- Fig. 2: geometry sensitivity with fixed measurement noise ----
geo = addUnifiedNoiseFields(geo);
requestedNoise = [0.10,0.01];
noises = unique(geo{:,{'NoiseTrans_mm','NoiseRot_deg'}},'rows');
idx = find(abs(noises(:,1)-requestedNoise(1))<1e-9 & ...
           abs(noises(:,2)-requestedNoise(2))<1e-9,1);
assert(~isempty(idx),'Required measurement-noise level 0.10 mm / 0.01 deg is absent.');
fixedNoise = noises(idx,:);
g = geo(abs(geo.NoiseTrans_mm-fixedNoise(1))<1e-9 & ...
        abs(geo.NoiseRot_deg-fixedNoise(2))<1e-9,:);
gLevels = sortrows(unique(g{:,{'DHLength_mm','DHAngle_deg'}},'rows'),1);
fig = figure('Color','w','Position',[100 100 1220 460]);
layout = tiledlayout(fig,1,2,'TileSpacing','compact','Padding','compact');
for metric = 1:2
    ax = nexttile(layout);hold(ax,'on');
    for j = 1:numel(key)
        [mu,sd] = aggregateByLevels(g,key(j),gLevels,fields{metric},'dh');
        errorbar(ax,1:size(gLevels,1),mu,sd, ...
            '-','Marker',markers{j},'Color',colors(j,:), ...
            'LineWidth',1.4,'MarkerSize',6,'CapSize',5);
    end
    grid(ax,'on');box(ax,'on');
    xlim(ax,[0.75,size(gLevels,1)+0.25]);
    xticks(ax,1:size(gLevels,1));
    xticklabels(ax,compose('%g / %g',gLevels(:,1),gLevels(:,2)));
    xlabel(ax,'MDH parameter perturbation SD (mm / deg)');
    ylabel(ax,yLabels{metric});
    set(ax,'FontName','Times New Roman','FontSize',10);
end
lg=legend(ax,label,'Orientation','horizontal','FontSize',9);
lg.Layout.Tile = 'south';
exportgraphics(fig,fullfile(outDir,'Fig_geometric_perturbations.png'),'Resolution',300);
% exportgraphics(fig,fullfile(outDir,'Fig_geometric_perturbations.svg'),'ContentType','vector');

print(fig, fullfile(outDir, 'Fig_geometric_perturbations.svg'),'-dsvg', '-painters');

close(fig);

% ---- Fig. 3: proposed method by BOTH measurement and geometry levels ----
proposed = geo(geo.Method=="poe_joint",:);
noiseLevels = sortrows(unique(proposed{:,{'NoiseTrans_mm','NoiseRot_deg'}},'rows'),1);
geoLevels = sortrows(unique(proposed{:,{'DHLength_mm','DHAngle_deg'}},'rows'),1);
fig = figure('Color','w','Position',[100 100 1220 440]);
layout = tiledlayout(fig,1,2,'TileSpacing','compact','Padding','compact');
for metric = 1:2
    ax = nexttile(layout);hold(ax,'on');
    for n = 1:size(noiseLevels,1)
        selected = proposed(abs(proposed.NoiseTrans_mm-noiseLevels(n,1))<1e-9 & ...
            abs(proposed.NoiseRot_deg-noiseLevels(n,2))<1e-9,:);
        [mu,sd] = aggregateByLevels(selected,"poe_joint",geoLevels,fields{metric},'dh');
        errorbar(ax,1:size(geoLevels,1),mu,sd,'-o','LineWidth',1.4, ...
            'MarkerSize',5,'CapSize',4);
    end
    grid(ax,'on');box(ax,'on');
    xticks(ax,1:size(geoLevels,1));
    xlim(ax,[0.75,size(geoLevels,1)+0.25]);
    xticklabels(ax,compose('%g / %g',geoLevels(:,1),geoLevels(:,2)));
    xlabel(ax,'MDH parameter perturbation SD (mm / deg)');
    ylabel(ax,yLabels{metric});
    set(ax,'FontName','Times New Roman','FontSize',10);
end
noiseLegend = cellstr(compose('Noise %g / %g',noiseLevels(:,1),noiseLevels(:,2)));
lg=legend(ax,noiseLegend,'Orientation','horizontal','FontSize',9);
lg.Layout.Tile = 'south';
exportgraphics(fig,fullfile(outDir,'Fig_proposed_geometry_noise.png'),'Resolution',300);
% exportgraphics(fig,fullfile(outDir,'Fig_proposed_geometry_noise.svg'),'ContentType','vector');

print(fig, fullfile(outDir, 'Fig_proposed_geometry_noise.svg'),'-dsvg', '-painters');


close(fig);

fprintf('Three figures (PNG + SVG) saved to %s\n',outDir);
end

function t = loadTrialsWithM0(path)
t=readtable(path,'TextType','string');
t.Method=string(t.Method);
if ~any(t.Method=="uncalibrated")
    parent=fileparts(path);
    referencePath=fullfile(parent,'uncalibrated_trials.csv');
    assert(isfile(referencePath), ...
        'M0 data absent. Supply companion uncalibrated_trials.csv: %s',referencePath);
    u=readtable(referencePath,'TextType','string');
    u.Method=string(u.Method);
    common = intersect(t.Properties.VariableNames,u.Properties.VariableNames,'stable');
    t = [t(:,common);u(:,common)];
end
end

function t = addUnifiedNoiseFields(t)
if ismember('SigmaTrans_mm',t.Properties.VariableNames)
    t.NoiseTrans_mm=t.SigmaTrans_mm;
    t.NoiseRot_deg=t.SigmaRot_deg;
end
end

function [mu,sd] = aggregateByLevels(t,method,levels,field,typ)
mu=nan(size(levels,1),1);
sd=zeros(size(levels,1),1);
for k=1:size(levels,1)
    switch typ
        case 'noise'
            take=t.Method==method & abs(t.NoiseTrans_mm-levels(k,1))<1e-9 & ...
                abs(t.NoiseRot_deg-levels(k,2))<1e-9;
        case 'dh'
            take=t.Method==method & abs(t.DHLength_mm-levels(k,1))<1e-9 & ...
                abs(t.DHAngle_deg-levels(k,2))<1e-9;
    end
    x=t.(field)(take);
    if ~isempty(x)
        mu(k)=mean(x);
        if numel(x)>1,sd(k)=std(x,0);end
    end
end
end
