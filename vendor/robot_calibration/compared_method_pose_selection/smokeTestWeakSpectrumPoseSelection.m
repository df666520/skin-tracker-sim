function [summary,trials,outDir] = smokeTestWeakSpectrumPoseSelection(runKR300)
%SMOKETESTWEAKSPECTRUMPOSESELECTION Synthetic invariants + optional KR300.
% Example: smokeTestWeakSpectrumPoseSelection();  % full smoke
%          smokeTestWeakSpectrumPoseSelection(false); % synthetic-only
if nargin < 1, runKR300 = true; end
here = fileparts(mfilename('fullpath'));
root = fileparts(here);
addpath(here,fullfile(root,'compared_method'), ...
    fullfile(root,'KR300_joint_handeye_simulation'), ...
    fullfile(root,'KR300_method_comparison','KR300_lambda_strategy_validation_v6'));

rng(1234,'twister');
Jpool = randn(6,30,50);
% Mimic low-sensitivity parameters, forcing an informative weak spectrum.
Jpool(:,end-3:end,:) = 0.005*Jpool(:,end-3:end,:);
Ns = 10;
common = { ...
    'ColumnNormalize',true,'Regularization',1e-8, ...
    'MaxPasses',5,'MinRetainedDGeomMean',0.98, ...
    'WeakObjective','min_eig','Weighting','length'};

greedy = selectWeakSpectrumPoseSet(Jpool,Ns,'Mode','d_opt_greedy',common{:});
dex = selectWeakSpectrumPoseSet(Jpool,Ns,'Mode','d_opt_exchange',common{:});
weak = selectWeakSpectrumPoseSet(Jpool,Ns,'Mode','weak_spectrum',common{:});
assert(numel(unique(weak.selectedIndices))==Ns);
assert(dex.dScore >= greedy.dScore-1e-8, ...
    'D-optimal exchange decreased D-score.');
assert(weak.dScore >= dex.dScore+log(0.98)-1e-8, ...
    'Weak-spectrum selection violated D-retention constraint.');
assert(weak.minEigenvalue >= dex.minEigenvalue - ...
    1e-10*max(1,dex.minEigenvalue), ...
    'Weak-spectrum selection decreased the weakest eigendirection.');

weakTail = selectWeakSpectrumPoseSet(Jpool,Ns, ...
    'Mode','weak_spectrum','WeakObjective','tail_harmonic', ...
    'WeakTailCount',3,common{1:8});
assert(weakTail.dScore >= dex.dScore+log(0.98)-1e-8);
fprintf('PASS: synthetic greedy/exchange/weak-spectrum tests.\n');

summary=[];trials=[];outDir='';
if runKR300
    [summary,trials,outDir] = testWeakSpectrumVsDOptimal( ...
        Seeds=42,NumCandidates=50,NumSelected=10,MaxPasses=2, ...
        ShowFigure=false,OutputFolder="weak_spectrum_smoke");
    assert(height(trials)==1);
    mustHave = {"WeakSpectrumPos_mm","DOptExchangePos_mm", ...
        "WeakSpectrumMinEig","DOptExchangeMinEig"};
    assert(all(ismember(mustHave,string(trials.Properties.VariableNames))));
    assert(isfile(fullfile(outDir,'summary.csv')));
    assert(isfile(fullfile(outDir,'paired_trials.csv')));
    assert(isfile(fullfile(outDir,'spectral_diagnostics.png')));
    fprintf('PASS: KR300 six-way smoke comparison.\n');
end
end
