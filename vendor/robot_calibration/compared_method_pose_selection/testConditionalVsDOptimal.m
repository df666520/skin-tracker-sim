function [summary,trials,outDir] = testConditionalVsDOptimal(varargin)
% Four-way paired comparison by default:
%   1) Proposed with length-scaled information (W = diag(1/L,1/L,1/L,1,1,1))
%   2) Proposed with unweighted information (W = eye(6))
%   3) Greedy D-optimal with unweighted information (W = eye(6))
%   4) Uniform random selection
%
% Only pose selection changes: all fits use identical weighted Lie-PoE LM,
% nominal AX=YB initialization, candidate/noise realizations and validation.
% Outputs are written together to results/conditional_dopt_random_fourway:
%   paired_trials.csv  : every seed and pose count, all four methods
%   summary.csv        : mean/std over seeds for each pose count
%   experiment.mat     : full tables and configuration
%   validation_errors.png : four-way position/rotation comparison
%
% Example:
%   [summary,trials,outDir] = testConditionalVsDOptimal( ...
%       'NumCandidates',100,'NumSelected',[10 20 30 40 50], ...
%       'Seeds',42:51,'Lambda',0.1);
%
% Backward compatibility: UseWeighting=true/false explicitly requests the
% legacy 3-arm comparison for one proposed variant; default [] runs 4 arms.
[summary,trials,outDir] = testSelectionWeightAblation(varargin{:},'Baseline','d_optimal');
end
