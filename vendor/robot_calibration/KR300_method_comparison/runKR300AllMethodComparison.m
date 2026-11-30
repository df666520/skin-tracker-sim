function comparison = runKR300AllMethodComparison(jointCfg, comparisonCfg, seed)
%RUNKR300ALLMETHODCOMPARISON Run proposed, Pan, HTM and future baselines.

thisDir = fileparts(mfilename('fullpath'));
addpath(thisDir);

if nargin < 2 || isempty(comparisonCfg)
    comparisonCfg = makeKR300AllMethodComparisonConfig();
else
    comparisonCfg = mergeStructLocal(makeKR300AllMethodComparisonConfig(), comparisonCfg);
end

addpath(comparisonCfg.jointDir);
addpath(comparisonCfg.panDir);
addpath(comparisonCfg.htmDir);
addpath(comparisonCfg.htmPoe2DhDir);

if nargin < 1 || isempty(jointCfg)
    jointCfg = makeDefaultJointHandeyeConfig();
else
    jointCfg = mergeStructLocal(makeDefaultJointHandeyeConfig(), jointCfg);
end

if nargin < 3 || isempty(seed)
    seed = comparisonCfg.seed;
end

% Respect the solver mode supplied by the caller. The default configuration
% remains "joint", while "joint_minimal_revolute" can be selected for
% the 30D physical revolute-axis comparison without modifying this runner.
if ~isfield(jointCfg, 'solver') || ~isfield(jointCfg.solver, 'mode') || isempty(jointCfg.solver.mode)
    jointCfg.solver.mode = "joint";
end
if isfield(comparisonCfg, 'proposed') && isfield(comparisonCfg.proposed, 'verbose')
    jointCfg.verbose = comparisonCfg.proposed.verbose;
end

if comparisonCfg.verbose
    fprintf('\n============================================================\n');
    fprintf('KR300 unified all-method comparison\n');
    fprintf('Seed                : %d\n', seed);
    fprintf('Methods             : %s\n', strjoin(cellstr(comparisonCfg.methodList), ', '));
    fprintf('============================================================\n\n');
end

tProposed = tic;
proposedResult = runJointHandeyeCase(jointCfg, seed);
proposedResult.comparisonRuntime_sec = toc(tProposed);

problem = buildKR300AllMethodProblem(proposedResult);

numMethods = numel(comparisonCfg.methodList);
methodResults = cell(numMethods, 1);
rows = repmat(emptyComparisonRow(), numMethods, 1);

for i = 1:numMethods
    methodName = string(comparisonCfg.methodList(i));
    methodResults{i} = runKR300ComparisonMethod( ...
        methodName, problem, comparisonCfg, proposedResult);
    rows(i) = comparisonRow(methodResults{i});
end

comparisonTable = struct2table(rows);

if comparisonCfg.verbose
    fprintf('\n--- Unified validation-set comparison ---\n');
    disp(comparisonTable);
end

comparison.cfg = comparisonCfg;
comparison.jointCfg = jointCfg;
comparison.seed = seed;
comparison.problem = problem;
comparison.proposedResult = proposedResult;
comparison.methodResults = methodResults;
comparison.table = comparisonTable;
comparison.figureFiles = strings(0,1);

if comparisonCfg.makePlots
    comparison.figureFiles = plotKR300AllMethodComparison( ...
        comparison, comparisonCfg.plot);
end

if comparisonCfg.saveResults
    if ~exist(comparisonCfg.outputDir, 'dir')
        mkdir(comparisonCfg.outputDir);
    end
    save(comparisonCfg.resultFile, 'comparison');
    writetable(comparisonTable, comparisonCfg.tableFile);
    if comparisonCfg.verbose
        fprintf('Saved comparison result: %s\n', comparisonCfg.resultFile);
        fprintf('Saved comparison table : %s\n', comparisonCfg.tableFile);
        for iFig = 1:numel(comparison.figureFiles)
            fprintf('Saved comparison figure: %s\n', comparison.figureFiles(iFig));
        end
    end
end
end

function row = emptyComparisonRow()
row = struct( ...
    'method', "", ...
    'label', "", ...
    'success', false, ...
    'runtime_sec', NaN, ...
    'iterations', NaN, ...
    'finalCost', NaN, ...
    'finalRank', NaN, ...
    'activeDim', NaN, ...
    'finalCondition', NaN, ...
    'meanPosErr_mm', NaN, ...
    'maxPosErr_mm', NaN, ...
    'meanRotErr_deg', NaN, ...
    'maxRotErr_deg', NaN, ...
    'XTransErr_mm', NaN, ...
    'XRotErr_deg', NaN, ...
    'YTransErr_mm', NaN, ...
    'YRotErr_deg', NaN, ...
    'meanAxisPointErr_mm', NaN, ...
    'meanAxisDirErr_deg', NaN, ...
    'calibClosureTrans_mm', NaN, ...
    'calibClosureRot_deg', NaN, ...
    'fkConversionError', NaN, ...
    'jacobianRelErr', NaN, ...
    'jacobianMaxColErr', NaN);
end

function row = comparisonRow(methodResult)
row = emptyComparisonRow();
row.method = methodResult.method;
row.label = methodResult.label;
row.success = methodResult.success;
row.runtime_sec = getFieldOrNaN(methodResult, 'runtime_sec');

ev = methodResult.eval;
row.meanPosErr_mm = getFieldOrNaN(ev, 'meanPosErr_mm');
row.maxPosErr_mm = getFieldOrNaN(ev, 'maxPosErr_mm');
row.meanRotErr_deg = getFieldOrNaN(ev, 'meanRotErr_deg');
row.maxRotErr_deg = getFieldOrNaN(ev, 'maxRotErr_deg');
row.XTransErr_mm = getFieldOrNaN(ev, 'XTransErr_mm');
row.XRotErr_deg = getFieldOrNaN(ev, 'XRotErr_deg');
row.YTransErr_mm = getFieldOrNaN(ev, 'YTransErr_mm');
row.YRotErr_deg = getFieldOrNaN(ev, 'YRotErr_deg');
row.meanAxisPointErr_mm = getFieldOrNaN(ev, 'meanAxisPointErr_mm');
row.meanAxisDirErr_deg = getFieldOrNaN(ev, 'meanAxisDirErr_deg');

if isfield(methodResult, 'info')
    info = methodResult.info;
    row.iterations = getFieldOrNaN(info, 'iterations');
    row.finalCost = getFieldOrNaN(info, 'finalCost');
    row.finalRank = getFieldOrNaN(info, 'finalRank');
    row.activeDim = getFieldOrNaN(info, 'activeDim');
    row.finalCondition = getFieldOrNaN(info, 'finalCondition');
    row.calibClosureTrans_mm = getFieldOrNaN(info, 'meanClosureTrans_mm');
    row.calibClosureRot_deg = getFieldOrNaN(info, 'meanClosureRot_deg');
    row.fkConversionError = getFieldOrNaN(info, 'fkConversionError');
    row.jacobianRelErr = getFieldOrNaN(info, 'jacobianRelErr');
    row.jacobianMaxColErr = getFieldOrNaN(info, 'jacobianMaxColErr');
end
end

function value = getFieldOrNaN(s, name)
if isstruct(s) && isfield(s, name) && ~isempty(s.(name))
    value = s.(name);
else
    value = NaN;
end
end

function out = mergeStructLocal(defaults, overrides)
out = defaults;
names = fieldnames(overrides);
for i = 1:numel(names)
    name = names{i};
    if isfield(out, name) && isstruct(out.(name)) && isstruct(overrides.(name))
        out.(name) = mergeStructLocal(out.(name), overrides.(name));
    else
        out.(name) = overrides.(name);
    end
end
end
