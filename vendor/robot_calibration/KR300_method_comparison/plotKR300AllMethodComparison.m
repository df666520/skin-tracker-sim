function figureFiles = plotKR300AllMethodComparison(comparison, plotCfg)
%PLOTKR300ALLMETHODCOMPARISON Plot unified comparison figures.

if nargin < 2 || isempty(plotCfg)
    plotCfg = struct();
end
plotCfg = fillPlotDefaults(plotCfg);

if plotCfg.saveFigures && ~exist(plotCfg.outputDir, 'dir')
    mkdir(plotCfg.outputDir);
end

T = comparison.table;
labels = makeShortLabels(string(T.label));
methodResults = comparison.methodResults;
figureFiles = strings(0,1);

fig = makeFigure(plotCfg, 'KR300 validation summary', [80,80,1100,720]);
tl = tiledlayout(fig, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
title(tl, 'Common validation-set summary', 'FontSize', 13);
plotMetricBar(nexttile(tl), labels, T.meanPosErr_mm, ...
    'Mean position error (mm)', true);
plotMetricBar(nexttile(tl), labels, T.maxPosErr_mm, ...
    'Max position error (mm)', true);
plotMetricBar(nexttile(tl), labels, T.meanRotErr_deg, ...
    'Mean rotation error (deg)', true);
plotMetricBar(nexttile(tl), labels, T.maxRotErr_deg, ...
    'Max rotation error (deg)', true);
figureFiles = saveComparisonFigure(fig, plotCfg, figureFiles, ...
    'kr300_all_validation_summary');

fig = makeFigure(plotCfg, 'KR300 parameter summary', [120,120,1100,720]);
tl = tiledlayout(fig, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
title(tl, 'Parameter and numerical diagnostics', 'FontSize', 13);
plotMetricBar(nexttile(tl), labels, T.XTransErr_mm, ...
    'X translation error (mm)', true);
plotMetricBar(nexttile(tl), labels, T.XRotErr_deg, ...
    'X rotation error (deg)', true);
plotMetricBar(nexttile(tl), labels, T.finalCondition, ...
    'Final condition number', true);
plotMetricBar(nexttile(tl), labels, T.activeDim, ...
    'Active parameter dimension', false);
figureFiles = saveComparisonFigure(fig, plotCfg, figureFiles, ...
    'kr300_all_parameter_summary');

fig = makeFigure(plotCfg, 'KR300 validation sample errors', [160,160,1120,720]);
tl = tiledlayout(fig, 2, 1, 'TileSpacing', 'compact', 'Padding', 'compact');
title(tl, 'Validation error over unseen poses', 'FontSize', 13);
plotValidationTrace(nexttile(tl), methodResults, 'posErr_mm', ...
    'Position error (mm)', true);
plotValidationTrace(nexttile(tl), methodResults, 'rotErr_deg', ...
    'Rotation error (deg)', true);
figureFiles = saveComparisonFigure(fig, plotCfg, figureFiles, ...
    'kr300_all_validation_sample_errors');

fig = makeFigure(plotCfg, 'KR300 convergence comparison', [200,200,900,600]);
ax = axes(fig);
plotConvergence(ax, methodResults);
figureFiles = saveComparisonFigure(fig, plotCfg, figureFiles, ...
    'kr300_all_convergence');
end

function plotCfg = fillPlotDefaults(plotCfg)
if ~isfield(plotCfg, 'visible')
    plotCfg.visible = "off";
end
if ~isfield(plotCfg, 'outputDir')
    plotCfg.outputDir = fullfile(pwd, 'figures');
end
if ~isfield(plotCfg, 'saveFigures')
    plotCfg.saveFigures = true;
end
if ~isfield(plotCfg, 'saveMatlabFigures')
    plotCfg.saveMatlabFigures = false;
end
if ~isfield(plotCfg, 'closeAfterSave')
    plotCfg.closeAfterSave = true;
end
end

function fig = makeFigure(plotCfg, figName, position)
fig = figure('Name', figName, 'Color', 'w', ...
    'Visible', char(plotCfg.visible), 'Position', position);
set(fig, 'DefaultAxesFontSize', 9);
set(fig, 'DefaultTextFontSize', 10);
end

function plotMetricBar(ax, labels, values, yLabelText, useLogScale)
values = values(:);
barValues = values;
finitePositive = isfinite(barValues) & barValues > 0;
if any(finitePositive)
    floorValue = min(barValues(finitePositive)) * 0.5;
else
    floorValue = realmin;
end
barValues(isfinite(barValues) & barValues <= 0) = floorValue;

x = 1:numel(labels);
b = bar(ax, x, barValues, 0.62, 'FaceColor', 'flat');
b.CData = methodColors(numel(labels));
xlim(ax, [0.4, numel(labels)+0.6]);
xticks(ax, x);
xticklabels(ax, labels);
ylabel(ax, yLabelText, 'FontSize', 9);
title(ax, yLabelText, 'FontSize', 10);
ax.TickLabelInterpreter = 'none';
ax.XTickLabelRotation = 0;

if useLogScale && any(finitePositive)
    ax.YScale = 'log';
    positiveValues = barValues(isfinite(barValues) & barValues > 0);
    if ~isempty(positiveValues)
        yMin = min(positiveValues);
        yMax = max(positiveValues);
        if yMin == yMax
            yMin = yMin / 10;
            yMax = yMax * 10;
        end
        ylim(ax, [max(yMin/3, realmin), yMax*3]);
    end
end
applyAxisStyle(ax);

for i = 1:numel(values)
    if isnan(values(i))
        text(ax, i, max(ax.YLim(1), floorValue), 'n/a', ...
            'HorizontalAlignment', 'center', ...
            'VerticalAlignment', 'bottom', 'FontSize', 8);
    elseif useLogScale && isfinite(values(i)) && values(i) == 0
        text(ax, i, barValues(i)*1.15, '0', ...
            'HorizontalAlignment', 'center', ...
            'VerticalAlignment', 'bottom', 'FontSize', 8);
    end
end
end

function plotValidationTrace(ax, methodResults, fieldName, yLabelText, useLogScale)
hold(ax, 'on');
colors = methodColors(numel(methodResults));
for i = 1:numel(methodResults)
    mr = methodResults{i};
    if ~isfield(mr, 'eval') || ~isfield(mr.eval, fieldName)
        continue;
    end
    values = mr.eval.(fieldName)(:);
    if isempty(values)
        continue;
    end
    plotValues = values;
    positive = isfinite(plotValues) & plotValues > 0;
    if any(positive)
        floorValue = min(plotValues(positive)) * 0.5;
    else
        floorValue = realmin;
    end
    plotValues(isfinite(plotValues) & plotValues <= 0) = floorValue;
    plot(ax, 1:numel(plotValues), plotValues, ...
        'LineWidth', 1.2, 'Color', colors(i,:), ...
        'DisplayName', char(mr.label));
end
hold(ax, 'off');
xlabel(ax, 'Validation sample index', 'FontSize', 10);
ylabel(ax, yLabelText, 'FontSize', 10);
title(ax, yLabelText, 'FontSize', 11);
legend(ax, 'Location', 'best', 'Interpreter', 'none', 'FontSize', 9);
if useLogScale
    ax.YScale = 'log';
end
applyAxisStyle(ax);
end

function plotConvergence(ax, methodResults)
hold(ax, 'on');
colors = methodColors(numel(methodResults));
for i = 1:numel(methodResults)
    mr = methodResults{i};
    if ~isfield(mr, 'info') || ~isfield(mr.info, 'cost') || isempty(mr.info.cost)
        continue;
    end
    cost = mr.info.cost(:);
    semilogy(ax, 0:numel(cost)-1, max(cost, realmin), ...
        'o-', 'LineWidth', 1.2, 'MarkerSize', 4, ...
        'Color', colors(i,:), 'DisplayName', char(mr.label));
end
hold(ax, 'off');
xlabel(ax, 'Iteration', 'FontSize', 10);
ylabel(ax, 'Weighted objective', 'FontSize', 10);
title(ax, 'Iterative solver convergence', 'FontSize', 11);
legend(ax, 'Location', 'best', 'Interpreter', 'none', 'FontSize', 9);
applyAxisStyle(ax);
end

function labels = makeShortLabels(labels)
labels = string(labels);
labels = replace(labels, "Nominal model", "Nominal");
labels = replace(labels, "Proposed joint Lie-LM", "Proposed");
labels = replace(labels, "HTM full", "HTM");
end

function colors = methodColors(numItems)
baseColors = [ ...
    0.0000, 0.4470, 0.7410; ...
    0.8500, 0.3250, 0.0980; ...
    0.4940, 0.1840, 0.5560; ...
    0.9290, 0.6940, 0.1250; ...
    0.4660, 0.6740, 0.1880; ...
    0.3010, 0.7450, 0.9330; ...
    0.6350, 0.0780, 0.1840];

if numItems <= size(baseColors,1)
    colors = baseColors(1:numItems,:);
else
    colors = lines(numItems);
end
end

function applyAxisStyle(ax)
grid(ax, 'on');
ax.FontSize = 9;
ax.LineWidth = 0.8;
ax.Box = 'on';
end

function figureFiles = saveComparisonFigure(fig, plotCfg, figureFiles, baseName)
if plotCfg.saveFigures
    pngFile = fullfile(plotCfg.outputDir, [char(baseName), '.png']);
    exportgraphics(fig, pngFile, 'Resolution', 300);
    figureFiles(end+1,1) = string(pngFile);
end

if plotCfg.saveMatlabFigures
    figFile = fullfile(plotCfg.outputDir, [char(baseName), '.fig']);
    savefig(fig, figFile);
    figureFiles(end+1,1) = string(figFile);
end

if plotCfg.closeAfterSave
    close(fig);
end
end
