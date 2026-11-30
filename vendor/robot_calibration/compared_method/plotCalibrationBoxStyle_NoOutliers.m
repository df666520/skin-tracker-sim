function plotCalibrationBoxStyle_NoOutliers(noiseCsv, geoCsv, outDir)
% PLOTCALIBRATIONBOXSTYLE_NOOUTLIERS  Grouped boxplots without outlier markers.
%
% Usage:
%   plotCalibrationBoxStyle_NoOutliers(noiseCsv, geoCsv, outDir)
%
% Input CSV: trial-level results (NOT summary.csv).
% Required columns: Method, ValMeanPos_mm, ValMeanRot_deg,
%                   NoiseTrans_mm, NoiseRot_deg.
% Legacy aliases SigmaTrans_mm / SigmaRot_deg are supported.
% Geometry CSV additionally needs DHLength_mm and DHAngle_deg.
% If M0 is stored separately, uncalibrated_trials.csv in the same
% folder will be loaded automatically.
%
% Outputs (600 dpi PNG, vector SVG, editable MATLAB FIG), all *_no_outliers:
%   Fig_noise_boxplots_no_outliers.png / .svg / .fig
%   Fig_geometry_boxplots_no_outliers.png / .svg / .fig
%   Fig_proposed_boxplots_no_outliers.png / .svg / .fig
%
% Custom boxplots: Q1/Q3, median, 1.5*IQR whiskers. Outlier dots hidden.
% All Y axes use LINEAR scale starting at zero; no display-value flooring.
% No Statistics Toolbox required. SVG uses print -dsvg -painters
% for compatibility with MATLAB versions lacking SVG exportgraphics.
%
% NOTE: Each point in a box is a TRIAL-LEVEL mean validation error.

fprintf('[NoOutliers] Running verified outlier-free renderer.\n');
if nargin < 2
    error('Usage: plotCalibrationBoxStyle_NoOutliers(noiseCsv, geoCsv, outDir)');
end
if nargin < 3 || isempty(outDir)
    outDir = fullfile(fileparts(geoCsv), 'paper_boxplots');
end
if ~isfolder(outDir)
    mkdir(outDir);
end

N = loadTrials(noiseCsv);
G = loadTrials(geoCsv);

methods = ["uncalibrated", "handeye_only", "handeye_then_kinematics", ...
           "mdh_point_icoa_free_y", "poe_joint"];
labels = {'M0: Uncalibrated', 'M1: Hand-eye', 'M2: Sequential', ...
          'M3: MDH-ICOA', 'M4: Proposed'};

% Low-saturation, paper-friendly colors (M4 is the highlight).
colors = [0.36 0.37 0.39;  % dark gray
          0.84 0.37 0.21;  % orange
          0.69 0.54 0.21;  % ochre
          0.53 0.43 0.63;  % purple
          0.14 0.44 0.72]; % blue

% -------- FIGURE 1: measurement noise (exclude exactly zero noise) -------
% noiseLevels = unique([N.NoiseTrans_mm,N.NoiseRot_deg],'rows');
% noiseLevels = sortrows(noiseLevels,[1 2]);
% noiseLevels = noiseLevels(any(noiseLevels > 0,2),:);


% -------- FIGURE 1: Measurement noise --------
% Only display Low, Medium, and High noise levels.
% Exclude the 1.00 mm / 0.05 deg condition.

noiseLevels = [
    0.02, 0.002;  % Low noise
    0.10, 0.010;  % Medium noise
    0.50, 0.030   % High noise
];

drawGroupedPlot(N, noiseLevels, ...
    'NoiseTrans_mm', 'NoiseRot_deg', ...
    methods, labels, colors, ...
    'Measurement noise level (mm / deg)', ...
    fullfile(outDir, 'Fig_noise_boxplots_no_outliers'));



assert(~isempty(noiseLevels),'No positive measurement noise levels found.');

% % drawGroupedPlot(N,noiseLevels,'NoiseTrans_mm','NoiseRot_deg', ...
% %     methods,labels,colors,'Measurement noise SD (mm / deg)', ...
% %     fullfile(outDir,'Fig_noise_boxplots_no_outliers'));

% -------- FIGURE 2: geometry (fixed measurement noise) -------------------
% Match Table II in the manuscript.
fixedNoise = [0.10,0.01];
g = G(isNear(G.NoiseTrans_mm,fixedNoise(1)) & ...
      isNear(G.NoiseRot_deg,fixedNoise(2)),:);
assert(~isempty(g), ...
    'Geometry CSV has no measurement-noise level 0.10 mm / 0.01 deg.');
assert(all(ismember({'DHLength_mm','DHAngle_deg'},g.Properties.VariableNames)), ...
    'Geometry CSV must contain DHLength_mm and DHAngle_deg.');

geometryLevels = unique([g.DHLength_mm,g.DHAngle_deg],'rows');
geometryLevels = sortrows(geometryLevels,[1 2]);

drawGroupedPlot(g,geometryLevels,'DHLength_mm','DHAngle_deg', ...
    methods,labels,colors,'MDH perturbation SD (mm / deg)', ...
    fullfile(outDir,'Fig_geometry_boxplots_no_outliers'));

% -------- FIGURE 3: proposed method vs geometry and measurement noise ----
p = G(G.Method == "poe_joint",:);
pNoise = unique([p.NoiseTrans_mm,p.NoiseRot_deg],'rows');
pNoise = sortrows(pNoise,[1 2]);
% Exclude the zero-noise case to avoid numerical precision near zero.
pNoise = pNoise(any(pNoise > 0,2),:);
if ~isempty(pNoise)
    p.PlotMethod = strings(height(p),1);
    pMethodKeys = strings(1,size(pNoise,1));
    pLabels = cell(1,size(pNoise,1));
    for k = 1:size(pNoise,1)
        pMethodKeys(k) = "noise_" + string(k);
        pLabels{k} = sprintf('Noise %g / %g',pNoise(k,1),pNoise(k,2));
        idx = isNear(p.NoiseTrans_mm,pNoise(k,1)) & ...
              isNear(p.NoiseRot_deg,pNoise(k,2));
        p.PlotMethod(idx) = pMethodKeys(k);
    end
    p.Method = p.PlotMethod;
    pLevels = unique([p.DHLength_mm,p.DHAngle_deg],'rows');
    pLevels = sortrows(pLevels,[1 2]);
    pColors = [0.84 0.37 0.21;0.14 0.44 0.72; ...
               0.36 0.61 0.47;0.53 0.43 0.63];
    if size(pNoise,1)>size(pColors,1)
        pColors = lines(size(pNoise,1));
    else
        pColors = pColors(1:size(pNoise,1),:);
    end
    drawGroupedPlot(p,pLevels,'DHLength_mm','DHAngle_deg', ...
        pMethodKeys,pLabels,pColors,'MDH perturbation SD (mm / deg)', ...
        fullfile(outDir,'Fig_proposed_boxplots_no_outliers'));
end
fprintf('\nBoxplots saved to:\n%s\n',outDir);
end

% ========================================================================
function T = loadTrials(csvPath)
assert(isfile(csvPath),'File does not exist: %s',csvPath);
T = readtable(csvPath,'TextType','string');
assert(ismember('Method',T.Properties.VariableNames), ...
    'The CSV is missing Method: %s',csvPath);
T.Method = strip(string(T.Method));

% Original noise-sensitivity experiment uses SigmaTrans/SigmaRot.
if ~ismember('NoiseTrans_mm',T.Properties.VariableNames)
    assert(all(ismember({'SigmaTrans_mm','SigmaRot_deg'},T.Properties.VariableNames)), ...
        'Noise columns not found in %s',csvPath);
    T.NoiseTrans_mm = T.SigmaTrans_mm;
    T.NoiseRot_deg = T.SigmaRot_deg;
end

if ~any(T.Method == "uncalibrated")
    companion = fullfile(fileparts(csvPath),'uncalibrated_trials.csv');
    assert(isfile(companion), ...
        'M0 not found; companion file missing: %s',companion);
    U = readtable(companion,'TextType','string');
    U.Method = strip(string(U.Method));
    if ~ismember('NoiseTrans_mm',U.Properties.VariableNames)
        U.NoiseTrans_mm = U.SigmaTrans_mm;
        U.NoiseRot_deg = U.SigmaRot_deg;
    end
    commonNames = intersect(T.Properties.VariableNames, ...
                             U.Properties.VariableNames,'stable');
    T = [T(:,commonNames); U(:,commonNames)];
end

req = {'Method','NoiseTrans_mm','NoiseRot_deg', ...
       'ValMeanPos_mm','ValMeanRot_deg'};
assert(all(ismember(req,T.Properties.VariableNames)), ...
    'Missing required trial data columns in %s',csvPath);
end

function tf = isNear(x,target)
tf = abs(x-target) < 1e-9;
end

function drawGroupedPlot(T,levels,levelCol1,levelCol2, ...
                         methods,labels,colors,xText,outStem)
metrics = {'ValMeanPos_mm','ValMeanRot_deg'};
yText = {'Validation position error (mm)', ...
         'Validation orientation error (deg)'};
nLevels = size(levels,1);
nMethods = numel(methods);

fig = figure('Color','w','Position',[80 80 1320 505], ...
    'Name','No outlier markers (verified)','NumberTitle','off');
lay = tiledlayout(fig,1,2,'TileSpacing','compact','Padding','compact');

for iMetric=1:2
    ax = nexttile(lay,iMetric);
    hold(ax,'on');
    set(ax,'Color','w','FontName','Times New Roman', ...
        'FontSize',11,'LineWidth',0.9, ...
        'TickDir','out','Box','on','YScale','linear', ...
        'XGrid','off','YGrid','on', ...
        'GridColor',[0.80 0.80 0.80],'GridAlpha',0.50, ...
        'XMinorGrid','off','YMinorGrid','off');

    % Group separators, similar to the supplied reference image.
    for s=1:nLevels-1
        xline(ax,s+0.5,'-','Color',[0.82 0.82 0.82], ...
            'LineWidth',0.75,'HandleVisibility','off');
    end

    shift = linspace(-0.35,0.35,nMethods);
    width = min(0.13,0.70/nMethods);
    seenY = [];
    for k=1:nLevels
        levelMask = isNear(T.(levelCol1),levels(k,1)) & ...
                    isNear(T.(levelCol2),levels(k,2));
        for j=1:nMethods
            take = levelMask & (T.Method == methods(j));
            values = T.(metrics{iMetric})(take);
            values = values(isfinite(values));
            if isempty(values)
                continue;
            end
            % Linear axis: autoscale by visible whiskers, not hidden outliers.
            [~, upperWhisker] = drawOneBox( ...
                ax,k+shift(j),values,colors(j,:),width);
            seenY = [seenY;upperWhisker]; %#ok<AGROW>
        end
    end
    assert(~isempty(seenY),'No data matched the configured methods.');

    % Defensive cleanup: hide any point markers on the data axes.
    % This does not remove observations from the statistics or alter whiskers.
    linesInAxis = findobj(ax,'Type','line');
    for iLine = 1:numel(linesInAxis)
        if ~strcmp(get(linesInAxis(iLine),'Marker'),'none')
            set(linesInAxis(iLine),'Marker','none');
        end
    end

    xlim(ax,[0.50,nLevels+0.50]);
    xticks(ax,1:nLevels);
    xticklabels(ax,cellstr(compose('%g / %g',levels(:,1),levels(:,2))));
    xlabel(ax,xText,'FontSize',11);
    ylabel(ax,yText{iMetric},'FontSize',11);
    % Use a zero baseline and leave room for visible whiskers only.
    yMax = max(seenY);
    if ~isfinite(yMax) || yMax <= 0
        yMax = 1;
    end
    ylim(ax,[0,1.12*yMax]);
    if iMetric==1
        title(ax,'(a) Position error','FontWeight','normal');
    else
        title(ax,'(b) Orientation error','FontWeight','normal');
    end
end

% Legend proxy markers do not modify data axes or affect axis limits.
ax = nexttile(lay,2);
proxies = gobjects(nMethods,1);
for j=1:nMethods
    proxies(j) = plot(ax,nan,nan,'s', ...
        'Color',colors(j,:),'MarkerFaceColor',lighten(colors(j,:),0.76), ...
        'MarkerSize',8,'LineWidth',1.3,'LineStyle','none');
end
legendHandle = legend(ax,proxies,labels, ...
    'Orientation','horizontal','Box','off','FontSize',10);
legendHandle.Layout.Tile = 'south';

% IMPORTANT: Save editable FIG FIRST so a PNG/SVG export failure will not
% prevent the MATLAB figure from being saved.
figFile = [outStem '.fig'];
savefig(fig,figFile);
fprintf('Saved editable FIG: %s\n',figFile);

% High-resolution PNG. Fall back to print for older MATLAB releases.
pngFile = [outStem '.png'];
try
    exportgraphics(fig,pngFile,'Resolution',600);
catch ME
    warning('exportgraphics PNG failed (%s); using print instead.',ME.message);
    try
        print(fig,pngFile,'-dpng','-r600');
    catch ME2
        warning('PNG export failed: %s',ME2.message);
    end
end

% SVG vector image: use print, not exportgraphics, for broad compatibility.
svgFile = [outStem '.svg'];
try
    set(fig,'Renderer','painters');
    print(fig,svgFile,'-dsvg','-painters');
catch ME
    warning('SVG export failed, but FIG remains saved: %s',ME.message);
end

% Do not delete .fig: close only the displayed in-memory figure.
close(fig);
end

function [low,high] = drawOneBox(ax,x,values,color,width)
values = sort(values(:));
q1 = linearQuantile(values,0.25);
md = linearQuantile(values,0.50);
q3 = linearQuantile(values,0.75);
IQR = q3-q1;
in = values(values>=q1-1.5*IQR & values<=q3+1.5*IQR);
if isempty(in)
    in = values;
end
low = min(in);
high = max(in);

% Whiskers and caps
plot(ax,[x x],[low q1],'-','Color',color,'LineWidth',1.0);
plot(ax,[x x],[q3 high],'-','Color',color,'LineWidth',1.0);
plot(ax,x+[-width/4,width/4],[low low],'-', ...
    'Color',color,'LineWidth',1.0);
plot(ax,x+[-width/4,width/4],[high high],'-', ...
    'Color',color,'LineWidth',1.0);

% Opaque pale box, retains a true vector fill in SVG.
fillColor = lighten(color,0.78);
patch(ax,x+[-width/2 width/2 width/2 -width/2], ...
    [q1 q1 q3 q3],fillColor, ...
    'EdgeColor',color,'LineWidth',1.35);
plot(ax,x+[-width/2,width/2],[md md],'-', ...
    'Color',color,'LineWidth',2.0);

% Outliers are intentionally not plotted.
% They remain excluded from the 1.5*IQR whiskers.
end

function rgb = lighten(c,amount)
% amount=1 means white; amount=0 means original color.
rgb = (1-amount)*c + amount*[1 1 1];
end

function q = linearQuantile(v,f)
% Quantile with linear interpolation; no prctile/toolbox needed.
v = sort(v(:));
N = numel(v);
if N==1
    q=v(1); return;
end
h=1+(N-1)*f;
i=floor(h); j=min(i+1,N);
q=v(i)+(h-i)*(v(j)-v(i));
end
