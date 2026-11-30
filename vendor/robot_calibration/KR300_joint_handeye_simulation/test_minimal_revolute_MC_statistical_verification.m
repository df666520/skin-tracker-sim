%% Monte-Carlo statistical verification: Full 6D twist vs Minimal revolute 4D
% Purpose:
%   Statistically verify whether the physically minimal revolute-axis
%   parameterization improves calibration robustness under measurement noise.
%
% Key design:
%   1) 42D Full 6D twist and 30D Minimal revolute 4D use EXACTLY the same
%      true robot, calibration poses, validation poses and noise realization
%      within each Monte-Carlo trial (paired comparison).
%   2) Three representative measurement-noise levels are tested.
%   3) Independent random seeds are used across MC trials and noise levels.
%   4) The script reports mean/std, paired improvement, 95% CI, win rate,
%      paired t-test (if available), exact sign-test, and Cohen's dz.
%
% Put this file in KR300_joint_handeye_simulation and run it directly.

clear; clc; close all;

thisDir = fileparts(mfilename('fullpath'));
addpath(thisDir);

%% ------------------------- User settings -------------------------------
numMC = 50;                  % Recommended: 30-50 for the paper
masterSeed = 42000;
numCalibrationSamples = 80;
numValidationSamples = 120;

% Noise levels used in the previous controlled tests.
noiseName = ["Low"; "Moderate"; "High"];
sigmaTrans_mm = [0.01; 0.03; 0.10];
sigmaRot_deg  = [0.002; 0.010; 0.050];

% Keep false for formal MC; analytical Jacobian has already been verified.
checkJacobian = false;
makePlots = true;
saveResults = true;

% Output folder.
timeStamp = datestr(now,'yyyymmdd_HHMMSS');
outDir = fullfile(thisDir, ['results_minimal_revolute_MC_' timeStamp]);
if ~exist(outDir,'dir')
    mkdir(outDir);
end

%% ------------------------- Common configuration ------------------------
base = makeDefaultJointHandeyeConfig();
base.numCalibrationSamples = numCalibrationSamples;
base.numValidationSamples = numValidationSamples;
base.checkJacobian = checkJacobian;
base.verbose = false;
base.makePlots = false;
base.saveResults = false;
base.keepFinalJacobian = false;
base.noise.enable = true;

% These are the metrics stored for every paired trial.
metricNames = [ ...
    "MeanPos_mm"; ...
    "MeanRot_deg"; ...
    "XTrans_mm"; ...
    "XRot_deg"; ...
    "MeanAxisPoint_mm"; ...
    "MeanAxisDir_deg"; ...
    "CondNorm"; ...
    "MinSigmaNorm"; ...
    "MaxWNormErr"; ...
    "MaxWDotV"; ...
    "Runtime_s"];

% true: lower value is better; false: higher value is better.
lowerIsBetter = [ ...
    true; true; true; true; true; true; ...
    true; false; true; true; true];

numNoise = numel(noiseName);
numMetric = numel(metricNames);

fullMetric = nan(numNoise,numMC,numMetric);
minMetric  = nan(numNoise,numMC,numMetric);
fullRank   = nan(numNoise,numMC);
minRank    = nan(numNoise,numMC);
fullDim    = nan(numNoise,numMC);
minDim     = nan(numNoise,numMC);
fullSuccess = false(numNoise,numMC);
minSuccess  = false(numNoise,numMC);
seedRecord  = nan(numNoise,numMC);

fprintf('\n============================================================\n');
fprintf('Monte-Carlo verification: Full 6D twist vs Minimal revolute 4D\n');
fprintf('Calibration samples : %d\n', numCalibrationSamples);
fprintf('Validation samples  : %d\n', numValidationSamples);
fprintf('MC trials/noise     : %d\n', numMC);
fprintf('Noise levels        : %d\n', numNoise);
fprintf('Output folder       : %s\n', outDir);
fprintf('============================================================\n\n');

%% ------------------------- Monte-Carlo loop ----------------------------
for iNoise = 1:numNoise
    fprintf('\n---------------- Noise %d/%d: %s ----------------\n', ...
        iNoise, numNoise, char(noiseName(iNoise)));
    fprintf('sigmaTrans = %.4f mm, sigmaRot = %.4f deg\n', ...
        sigmaTrans_mm(iNoise), sigmaRot_deg(iNoise));

    cfgNoise = base;
    cfgNoise.noise.sigmaTrans_mm = sigmaTrans_mm(iNoise);
    cfgNoise.noise.sigmaRot_deg = sigmaRot_deg(iNoise);

    for iMC = 1:numMC
        % Noise-level offset ensures statistical independence across noise cases.
        % Within one trial, BOTH methods receive exactly the same seed.
        seed = masterSeed + (iNoise-1)*100000 + iMC;
        seedRecord(iNoise,iMC) = seed;

        cfgFull = cfgNoise;
        cfgFull.solver.mode = "joint";
        t0 = tic;
        resultFull = runJointHandeyeCase(cfgFull,seed);
        runtimeFull = toc(t0);

        cfgMin = cfgNoise;
        cfgMin.solver.mode = "joint_minimal_revolute";
        t0 = tic;
        resultMin = runJointHandeyeCase(cfgMin,seed);
        runtimeMin = toc(t0);

        % Paired-data sanity check. These should be machine-identical.
        qDiff = norm(resultFull.qCal-resultMin.qCal,'fro') + ...
                norm(resultFull.qVal-resultMin.qVal,'fro');
        bDiff = norm(resultFull.Bcal_meas(:)-resultMin.Bcal_meas(:));
        if qDiff > 1e-12 || bDiff > 1e-10
            error(['Paired-data check failed at noise %d, MC %d. ' ...
                   'qDiff=%.3e, bDiff=%.3e'], iNoise, iMC, qDiff, bDiff);
        end

        fullMetric(iNoise,iMC,:) = extractMetrics(resultFull,runtimeFull);
        minMetric(iNoise,iMC,:)  = extractMetrics(resultMin,runtimeMin);
        fullRank(iNoise,iMC) = resultFull.history.finalRank;
        minRank(iNoise,iMC)  = resultMin.history.finalRank;
        fullDim(iNoise,iMC)  = resultFull.history.numParameters;
        minDim(iNoise,iMC)   = resultMin.history.numParameters;
        fullSuccess(iNoise,iMC) = resultFull.success;
        minSuccess(iNoise,iMC)  = resultMin.success;

        fprintf(['[%s | MC %02d/%02d] Pos %.4e -> %.4e mm | ' ...
                 'Rot %.4e -> %.4e deg | Xtrans %.4e -> %.4e mm\n'], ...
            char(noiseName(iNoise)), iMC, numMC, ...
            fullMetric(iNoise,iMC,1), minMetric(iNoise,iMC,1), ...
            fullMetric(iNoise,iMC,2), minMetric(iNoise,iMC,2), ...
            fullMetric(iNoise,iMC,3), minMetric(iNoise,iMC,3));
    end
end

%% ------------------------- Raw trial table -----------------------------
numRawRows = numNoise*numMC*2;
NoiseLevel = strings(numRawRows,1);
SigmaTrans_mm = nan(numRawRows,1);
SigmaRot_deg = nan(numRawRows,1);
Trial = nan(numRawRows,1);
Seed = nan(numRawRows,1);
Method = strings(numRawRows,1);
Success = false(numRawRows,1);
Dim = nan(numRawRows,1);
Rank = nan(numRawRows,1);
rawMetric = nan(numRawRows,numMetric);

row = 0;
for iNoise = 1:numNoise
    for iMC = 1:numMC
        row = row + 1;
        NoiseLevel(row) = noiseName(iNoise);
        SigmaTrans_mm(row) = sigmaTrans_mm(iNoise);
        SigmaRot_deg(row) = sigmaRot_deg(iNoise);
        Trial(row) = iMC;
        Seed(row) = seedRecord(iNoise,iMC);
        Method(row) = "Full 6D twist";
        Success(row) = fullSuccess(iNoise,iMC);
        Dim(row) = fullDim(iNoise,iMC);
        Rank(row) = fullRank(iNoise,iMC);
        rawMetric(row,:) = reshape(fullMetric(iNoise,iMC,:),1,[]);

        row = row + 1;
        NoiseLevel(row) = noiseName(iNoise);
        SigmaTrans_mm(row) = sigmaTrans_mm(iNoise);
        SigmaRot_deg(row) = sigmaRot_deg(iNoise);
        Trial(row) = iMC;
        Seed(row) = seedRecord(iNoise,iMC);
        Method(row) = "Minimal revolute 4D";
        Success(row) = minSuccess(iNoise,iMC);
        Dim(row) = minDim(iNoise,iMC);
        Rank(row) = minRank(iNoise,iMC);
        rawMetric(row,:) = reshape(minMetric(iNoise,iMC,:),1,[]);
    end
end

rawTable = table(NoiseLevel,SigmaTrans_mm,SigmaRot_deg,Trial,Seed,Method, ...
    Success,Dim,Rank);
for j = 1:numMetric
    rawTable.(metricNames(j)) = rawMetric(:,j);
end

%% ------------------------- Paired statistics ---------------------------
summaryTable = table();

for iNoise = 1:numNoise
    validPairBase = ...
    (fullRank(iNoise,:) == fullDim(iNoise,:)) & ...
    (minRank(iNoise,:)  == minDim(iNoise,:));

    for j = 1:numMetric
        f = squeeze(fullMetric(iNoise,:,j));
        m = squeeze(minMetric(iNoise,:,j));
        f = f(:);
        m = m(:);

        valid = validPairBase(:) & isfinite(f) & isfinite(m);
        f = f(valid);
        m = m(valid);

        if lowerIsBetter(j)
            benefit = f - m;  % positive => Minimal is better
        else
            benefit = m - f;  % positive => Minimal is better
        end

        nPair = numel(benefit);
        fullMean = mean(f);
        fullStd = std(f,0);
        minMean = mean(m);
        minStd = std(m,0);

        if abs(fullMean) > eps
            if lowerIsBetter(j)
                improvementPct = 100*(fullMean-minMean)/abs(fullMean);
            else
                improvementPct = 100*(minMean-fullMean)/abs(fullMean);
            end
        else
            improvementPct = NaN;
        end

        benefitMean = mean(benefit);
        benefitStd = std(benefit,0);
        benefitSEM = benefitStd/sqrt(max(nPair,1));
        ciLow = benefitMean - 1.96*benefitSEM;
        ciHigh = benefitMean + 1.96*benefitSEM;

        % Paired t-test if Statistics and Machine Learning Toolbox exists.
        pairedT_p = NaN;
        if exist('ttest','file') == 2 && nPair >= 2
            try
                [~,pairedT_p,ci] = ttest(benefit,0,'Alpha',0.05);
                ciLow = ci(1);
                ciHigh = ci(2);
            catch
                pairedT_p = NaN;
            end
        end

        % Exact two-sided sign test, implemented without toolbox dependency.
        signTest_p = exactSignTestP(benefit);

        if benefitStd > 0
            cohensDz = benefitMean/benefitStd;
        else
            cohensDz = NaN;
        end

        winRatePct = 100*mean(benefit > 0);
        tieRatePct = 100*mean(abs(benefit) <= 10*eps(max(abs(benefit))+1));

        oneRow = table( ...
            noiseName(iNoise), sigmaTrans_mm(iNoise), sigmaRot_deg(iNoise), ...
            metricNames(j), lowerIsBetter(j), nPair, ...
            fullMean, fullStd, minMean, minStd, improvementPct, ...
            benefitMean, ciLow, ciHigh, winRatePct, tieRatePct, ...
            pairedT_p, signTest_p, cohensDz, ...
            'VariableNames', { ...
            'NoiseLevel','SigmaTrans_mm','SigmaRot_deg','Metric','LowerIsBetter', ...
            'ValidPairs','FullMean','FullStd','MinimalMean','MinimalStd', ...
            'ImprovementPct','PairedBenefitMean','CI95Low','CI95High', ...
            'WinRatePct','TieRatePct','PairedT_p','SignTest_p','CohensDz'});

        summaryTable = [summaryTable; oneRow]; %#ok<AGROW>
    end
end

%% ------------------------- Console summary -----------------------------
fprintf('\n\n================ MONTE-CARLO SUMMARY =================\n');
for iNoise = 1:numNoise
    fprintf('\n--- %s noise: %.3f mm / %.3f deg ---\n', ...
        char(noiseName(iNoise)), sigmaTrans_mm(iNoise), sigmaRot_deg(iNoise));

    coreMetrics = ["MeanPos_mm","MeanRot_deg","XTrans_mm","XRot_deg", ...
                   "MeanAxisPoint_mm","MeanAxisDir_deg","CondNorm","MinSigmaNorm"];
    mask = summaryTable.NoiseLevel == noiseName(iNoise) & ...
           ismember(summaryTable.Metric,coreMetrics);
    disp(summaryTable(mask,{ ...
        'Metric','ValidPairs','FullMean','FullStd','MinimalMean','MinimalStd', ...
        'ImprovementPct','PairedBenefitMean','CI95Low','CI95High', ...
        'WinRatePct','PairedT_p','SignTest_p','CohensDz'}));
end

fprintf('\nSuccessful paired trials:\n');
for iNoise = 1:numNoise
    nSuccess = sum(fullSuccess(iNoise,:) & minSuccess(iNoise,:));
    fprintf('%-10s : %d / %d\n', char(noiseName(iNoise)), nSuccess, numMC);
end

%% ------------------------- Save results -------------------------------
if saveResults
    rawCsv = fullfile(outDir,'MC_raw_trials.csv');
    summaryCsv = fullfile(outDir,'MC_paired_statistics.csv');
    matFile = fullfile(outDir,'MC_statistical_verification.mat');

    writetable(rawTable,rawCsv);
    writetable(summaryTable,summaryCsv);

    experimentConfig = struct();
    experimentConfig.numMC = numMC;
    experimentConfig.masterSeed = masterSeed;
    experimentConfig.numCalibrationSamples = numCalibrationSamples;
    experimentConfig.numValidationSamples = numValidationSamples;
    experimentConfig.noiseName = noiseName;
    experimentConfig.sigmaTrans_mm = sigmaTrans_mm;
    experimentConfig.sigmaRot_deg = sigmaRot_deg;
    experimentConfig.metricNames = metricNames;
    experimentConfig.lowerIsBetter = lowerIsBetter;
    experimentConfig.baseConfig = base;

    save(matFile,'experimentConfig','rawTable','summaryTable', ...
        'fullMetric','minMetric','fullRank','minRank','fullDim','minDim', ...
        'fullSuccess','minSuccess','seedRecord','-v7.3');

    fprintf('\nSaved raw trials     : %s\n', rawCsv);
    fprintf('Saved paired stats   : %s\n', summaryCsv);
    fprintf('Saved MATLAB results : %s\n', matFile);
end

%% ------------------------- Optional plots -----------------------------
if makePlots
    plotMetricMC(1,'Mean position error (mm)','MeanPos', ...
        noiseName,fullMetric,minMetric,outDir);
    plotMetricMC(2,'Mean rotation error (deg)','MeanRot', ...
        noiseName,fullMetric,minMetric,outDir);
    plotMetricMC(3,'Hand-eye translation error (mm)','XTrans', ...
        noiseName,fullMetric,minMetric,outDir);
    plotMetricMC(4,'Hand-eye rotation error (deg)','XRot', ...
        noiseName,fullMetric,minMetric,outDir);
    plotMetricMC(5,'Mean axis-point error (mm)','AxisPoint', ...
        noiseName,fullMetric,minMetric,outDir);
    plotMetricMC(6,'Mean axis-direction error (deg)','AxisDir', ...
        noiseName,fullMetric,minMetric,outDir);
end

fprintf('\nMonte-Carlo statistical verification complete.\n');

%% ========================= Local functions ============================
function v = extractMetrics(result,runtime_s)
% Keep the order synchronized with metricNames above.
v = [ ...
    result.post.meanPosErr_mm, ...
    result.post.meanRotErr_deg, ...
    result.post.XTransErr_mm, ...
    result.post.XRotErr_deg, ...
    result.post.meanAxisPointErr_mm, ...
    result.post.meanAxisDirErr_deg, ...
    result.history.finalObservabilityColumnNormalized.condition, ...
    result.history.finalObservabilityColumnNormalized.minSingular, ...
    result.post.maxAbsWNormMinusOne, ...
    result.post.maxAbsWDotV, ...
    runtime_s];
end

function p = exactSignTestP(d)
% Exact two-sided sign test for paired differences, no toolbox required.
% Zero differences are ignored.
d = d(isfinite(d));
tol = 10*eps(max(abs(d))+1);
d = d(abs(d) > tol);
n = numel(d);
if n == 0
    p = 1;
    return;
end
nPlus = sum(d > 0);
nMinus = n - nPlus;
k = min(nPlus,nMinus);

j = 0:k;
logProb = gammaln(n+1) - gammaln(j+1) - gammaln(n-j+1) - n*log(2);
pOne = sum(exp(logProb));
p = min(1,2*pOne);
end

function plotMetricMC(metricIdx,yLabel,fileTag,noiseName,fullMetric,minMetric,outDir)
% Mean +/- standard deviation across MC trials.
numNoise = numel(noiseName);
x = 1:numNoise;

fMean = zeros(numNoise,1);
fStd  = zeros(numNoise,1);
mMean = zeros(numNoise,1);
mStd  = zeros(numNoise,1);
for i = 1:numNoise
    fv = squeeze(fullMetric(i,:,metricIdx));
    mv = squeeze(minMetric(i,:,metricIdx));
    fMean(i) = mean(fv,'omitnan');
    fStd(i)  = std(fv,0,'omitnan');
    mMean(i) = mean(mv,'omitnan');
    mStd(i)  = std(mv,0,'omitnan');
end

fig = figure('Color','w');
hold on; grid on; box on;
errorbar(x,fMean,fStd,'-o','LineWidth',1.2,'MarkerSize',6);
errorbar(x,mMean,mStd,'-s','LineWidth',1.2,'MarkerSize',6);
xlim([0.7,numNoise+0.3]);
xticks(x);
xticklabels(cellstr(noiseName));
xlabel('Measurement noise level');
ylabel(yLabel);
legend('Full 6D twist','Minimal revolute 4D','Location','best');
title([fileTag ' Monte-Carlo mean \pm std']);

savefig(fig,fullfile(outDir,[fileTag '_MC.fig']));
try
    exportgraphics(fig,fullfile(outDir,[fileTag '_MC.png']),'Resolution',300);
catch
    saveas(fig,fullfile(outDir,[fileTag '_MC.png']));
end
end
