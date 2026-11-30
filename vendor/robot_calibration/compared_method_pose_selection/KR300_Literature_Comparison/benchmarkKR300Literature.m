function R = benchmarkKR300Literature(Nc,Ns,seeds,opt)
%BENCHMARKKR300LITERATURE Run literature selectors on original KR300 trials.
% R = benchmarkKR300Literature;
% R = benchmarkKR300Literature(300,60,42:44,TimingRepeats=3);
% Add the folder containing this file to the path, as with the old benchmark.
% Optional OffGrid hooks, limits, delta, and report fields are described in README.
arguments
    Nc (1,1) double {mustBeInteger,mustBePositive} = 300
    Ns (1,1) double {mustBeInteger,mustBePositive} = 60
    seeds (1,:) double {mustBeInteger,mustBeNonnegative} = 42:44
    opt.MaxPasses (1,1) double {mustBeInteger,mustBeNonnegative} = 5
    opt.TimingRepeats (1,1) double {mustBeInteger,mustBePositive} = 3
    opt.MitchellStarts (1,1) double {mustBeInteger,mustBePositive} = 1
    opt.IncludeMitchellTenStarts (1,1) logical = true
    opt.JiaStarts (1,1) double {mustBeInteger,mustBePositive} = 3
    opt.ShrinkK (1,1) double {mustBeInteger,mustBePositive} = 1
    opt.OffGrid (1,1) struct = struct()
end
assert(Ns<=Nc && ~isempty(seeds) && numel(unique(seeds))==numel(seeds), ...
    'Require 1<=Ns<=Nc and distinct nonempty seeds.');
assert(all(seeds<=2^32-1),'Seeds must fit uint32.');
here=fileparts(mfilename('fullpath'));
parent=fileparts(here);
for folder={fullfile(parent,'compared_method'),fullfile(parent,'KR300_joint_handeye_simulation'), ...
        fullfile(parent,'KR300_method_comparison','KR300_lambda_strategy_validation_v6')}
    if isfolder(folder{1}), addpath(folder{1}); end
end
addpath(here,'-begin');
for name=["makeDefaultJointHandeyeConfig","runJointHandeyeCase","estimateNominalAXYB"]
    assert(~isempty(which(name)),'Add the original project function %s to the MATLAB path.',name);
end
cfg=makeDefaultJointHandeyeConfig();
cfg.solver.mode="joint_minimal_revolute"; cfg.numCalibrationSamples=Nc;
cfg.verbose=false; cfg.checkJacobian=false; cfg.keepFinalJacobian=false;
cfg.makePlots=false; cfg.saveResults=false;
cfg.noise.enable=true; cfg.noise.sigmaTrans_mm=.1; cfg.noise.sigmaRot_deg=.01;
off=opt.OffGrid;
refine=~isempty(fieldnames(off));
if refine
    assert(all(isfield(off,{'rawJacobianFcn','limits','delta'})) && ...
        isa(off.rawJacobianFcn,'function_handle'),'OffGrid requires rawJacobianFcn, limits and delta.');
    if isfield(off,'validateFcn')
        assert(isa(off.validateFcn,'function_handle'),'OffGrid.validateFcn must be a function handle.');
    end
end
cases=cell(numel(seeds),1); tables=cases; Jpool=[];
for k=1:numel(seeds)
    seed=seeds(k);
    Jpool=[];
    base=runJointHandeyeCase(cfg,seed,@estimateNominalAXYB,@capturePool);
    assert(size(Jpool,3)==Nc && size(base.qCal,1)==Nc && ...
        isequal(base.selection.selectedIndices(:),(1:Nc)'), ...
        'Full-pool callback must return every calibration pose in its original order.');
    extra={};
    if refine
        extra={'RawJacobianFcn',@(qnew) off.rawJacobianFcn(qnew,base,cfg,seed), ...
            'Limits',off.limits,'Delta',off.delta};
        if isfield(off,'feasibleFcn')
            assert(isa(off.feasibleFcn,'function_handle'),'OffGrid.feasibleFcn must be a function handle.');
            extra(end+1:end+2)={'FeasibleFcn',@(qnew) off.feasibleFcn(qnew,base,cfg,seed)};
        end
    end
    data=compareLiteraturePoseDesigns(Jpool,Ns,seed,'Q',base.qCal, ...
        'CharacteristicLength',cfg.characteristicLength,'TimingRepeats',opt.TimingRepeats, ...
        'MitchellStarts',opt.MitchellStarts,'IncludeMitchellTenStarts',opt.IncludeMitchellTenStarts, ...
        'JiaStarts',opt.JiaStarts,...
        'MaxPasses',opt.MaxPasses,'ShrinkK',opt.ShrinkK,extra{:});
    T=data.table; T.Pos_mm=nan(height(T),1); T.Rot_deg=T.Pos_mm;
    for j=1:height(T)
        ids=sort(data.selectedIndices{j});
        if ~isempty(ids)
            validation=runJointHandeyeCase(cfg,seed,@estimateNominalAXYB, ...
                @(J) replaySelection(J,Jpool,ids));
            actual=validation.selection.selectedIndices(:);
            assert(isequal(actual,ids(:)) && isequal(validation.qCal,base.qCal(ids,:)) && ...
                isequal(validation.Bcal_meas,base.Bcal_meas(:,:,ids)), ...
                'The replay differs from the selected calibration measurements.');
        elseif ~isempty(data.selectedQ{j}) && isfield(off,'validateFcn')
            validation=off.validateFcn(data.selectedQ{j},base,cfg,seed);
            assert(isequal(validation.qCal,data.selectedQ{j}), ...
                'The validation adapter must calibrate using the refined coordinates.');
        else
            continue
        end
        assert(isequal(base.X_initial,validation.X_initial) && isequal(base.Y_used,validation.Y_used) && ...
            isequal(base.qVal,validation.qVal) && isequal(base.Bval_true,validation.Bval_true), ...
            'All fits must use the same initialization and held-out validation data.');
        T.Pos_mm(j)=validation.post.meanObservedPointErr_mm;
        T.Rot_deg(j)=validation.post.meanRotErr_deg;
    end
    data.table=T; cases{k}=data; tables{k}=T;
    disp(T(:,{'Seed','Method','Search_s','MinEig','DRel','Pos_mm','Rot_deg'}));
end
trials=vertcat(tables{:}); methods=unique(trials.Method,'stable');
columns={'Search_s','O1','O3','MinEig','DRel','Pos_mm','Rot_deg'};
values=nan(numel(methods),numel(columns)); validFits=zeros(numel(methods),1);
for m=1:numel(methods)
    ix=trials.Method==methods(m);
    values(m,:)=median(trials{ix,columns},1,'omitnan');
    validFits(m)=sum(isfinite(trials.Pos_mm(ix)) & isfinite(trials.Rot_deg(ix)));
end
summary=[table(methods,validFits,'VariableNames',{'Method','ValidatedSeeds'}), ...
    array2table(values,'VariableNames',columns)];
disp(summary);
R=struct('summary',summary,'trials',trials,'cases',{cases},'settings',opt, ...
    'Nc',Nc,'Ns',Ns,'seeds',seeds,'matlabVersion',version,'platform',computer);
    function selection=capturePool(J)
        Jpool=J;
        selection=struct('selectedIndices',1:Nc);
    end
end

function selection=replaySelection(J,expected,indices)
assert(isequal(J,expected),'The project regenerated a different candidate Jacobian pool.');
selection=struct('selectedIndices',indices(:)');
end
