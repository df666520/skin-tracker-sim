function report = compareLiteraturePoseDesigns(Jpool,Ns,seed,opt)
%COMPARELITERATUREPOSEDESIGNS Compare full selectors on paired raw Jacobians.
% Jpool: 6-by-p-by-Nc, translation rows in mm and orientation rows in rad.
% Optional refinement: Q, Limits, Delta use matching angular units.
% RawJacobianFcn(Qnew) must return raw 6-by-p-by-size(Qnew,1) derivatives
% at exactly the same model, frame and linearization point as Jpool.
arguments
    Jpool (:,:,:) double {mustBeReal,mustBeFinite}
    Ns (1,1) double {mustBePositive,mustBeInteger}
    seed (1,1) double {mustBeInteger,mustBeNonnegative} = 42
    opt.CharacteristicLength (1,1) double {mustBePositive,mustBeFinite} = 1000
    opt.Regularization (1,1) double {mustBePositive,mustBeFinite} = 1e-8
    opt.MinRetainedDGeomMean (1,1) double {mustBePositive,mustBeFinite} = .98
    opt.MaxPasses (1,1) double {mustBeInteger,mustBeNonnegative} = 5
    opt.TimingRepeats (1,1) double {mustBeInteger,mustBePositive} = 3
    opt.MitchellStarts (1,1) double {mustBeInteger,mustBePositive} = 1
    opt.IncludeMitchellTenStarts (1,1) logical = true
    opt.JiaStarts (1,1) double {mustBeInteger,mustBePositive} = 3
    opt.ShrinkK (1,1) double {mustBeInteger,mustBePositive} = 1
    opt.Q double {mustBeFinite,mustBeReal} = []
    opt.RawJacobianFcn = []
    opt.FeasibleFcn = []
    opt.Limits double {mustBeFinite,mustBeReal} = []
    opt.Delta double {mustBeFinite,mustBeReal} = []
end
[rows,p,Nc] = size(Jpool);
assert(rows==6 && p>0 && Ns>=ceil(p/6) && Ns<=Nc,'Check Jacobian dimensions and Ns.');
assert(opt.MinRetainedDGeomMean<=1,'Retention floor must be <=1.');
assert(isempty(opt.Q) || size(opt.Q,1)==Nc,'Expected one joint configuration per Jacobian.');
W = diag([ones(1,3)/opt.CharacteristicLength,ones(1,3)]);
doRefine = ~isempty(opt.RawJacobianFcn);
if doRefine
    assert(isa(opt.RawJacobianFcn,'function_handle') && ~isempty(opt.Q) && ...
        ~isempty(opt.Limits) && ~isempty(opt.Delta),'Refinement needs Q, Limits, Delta and RawJacobianFcn.');
    if ~isempty(opt.FeasibleFcn)
        assert(isa(opt.FeasibleFcn,'function_handle'),'FeasibleFcn must be a function handle.');
        ok=opt.FeasibleFcn(opt.Q);
        assert(islogical(ok) && isvector(ok) && numel(ok)==Nc && all(ok(:)), ...
            'Off-grid feasibility must accept every original candidate in the comparison.');
    end
    ix = unique(round(linspace(1,Nc,min(7,Nc))));
    returned = opt.RawJacobianFcn(opt.Q(ix,:));
    expected = Jpool(:,:,ix);
    assert(isequal(size(expected),size(returned)) && all(isfinite(returned(:))), ...
        'Arbitrary-pose Jacobian callback returned an inconsistent shape or nonfinite values.');
    weightedExpected = pagemtimes(W,expected);
    weightedError = pagemtimes(W,returned-expected);
    relative = vecnorm(reshape(weightedError,[],numel(ix))) ./ ...
        max(vecnorm(reshape(weightedExpected,[],numel(ix))),eps);
    assert(all(relative<2e-5),'Arbitrary-pose Jacobians disagree with the fixed pool at known poses.');
end
method = ["Mitchell_DETMAX";"Jia_discrete";"Proposed_screened";"Proposed_adaptive"];
if doRefine, method(end+1) = "Jia_refined"; end
tenStarts = opt.IncludeMitchellTenStarts && opt.MitchellStarts~=10;
runners=1:4;
if tenStarts
    method(end+1)="Mitchell_DETMAX_x10";
    runners(end+1)=5;
end
nr = numel(method);
samples = nan(opt.TimingRepeats,nr);
records = cell(numel(runners),1);
for rep=1:opt.TimingRepeats
    % Rotate execution order across timing repeats and pools.
    order = circshift(runners,[0,mod(seed+rep,numel(runners))]);
    for m=order
        if m<=2 || m==5
            t=tic;
            [Jbar,scale]=weightedPool(Jpool,W);
            prep=toc(t);
        end
        switch m
            case {1,5}
                starts=opt.MitchellStarts; column=1;
                if m==5, starts=10; column=nr; end
                t=tic;
                rec=mitchellPoseDesign(Jbar,Ns,Seed=seed,NumStarts=starts);
                samples(rep,column)=prep+toc(t);
            case 2
                args=struct('repeats',opt.JiaStarts,'Q',opt.Q,'shrinkK',opt.ShrinkK);
                if doRefine
                    args.feasibleFcn=opt.FeasibleFcn;
                    args.limits=opt.Limits;
                    args.delta=opt.Delta;
                    args.jacobianFcn=@(qnew) pagemtimes(W,opt.RawJacobianFcn(qnew)) .* scale;
                end
                rec=jiaPoseDesign(Jbar,Ns,seed,args);
                samples(rep,2)=prep+rec.discrete.seconds;
                if doRefine && ~isempty(rec.refined)
                    samples(rep,5)=prep+rec.refined.seconds;
                end
            case {3,4}
                backends=["screened","adaptive"];
                t=tic;
                rec=literaturepose.selectWeakSpectrumPoseSet(Jpool,Ns,Mode="weak_spectrum", ...
                    Weighting="length",ColumnNormalize=true,CharacteristicLength=opt.CharacteristicLength, ...
                    SeedBackend="auto",SearchBackend=backends(m-2),WeakObjective="min_eig", ...
                    WeakTailCount=min(3,p),MaxPasses=opt.MaxPasses,Regularization=opt.Regularization, ...
                    MinRetainedDGeomMean=opt.MinRetainedDGeomMean);
                samples(rep,m)=toc(t);
        end
        records{m}=rec;
    end
end
[Jbar,~]=weightedPool(Jpool,W);
detmax=records{1}; jia=records{2}; proposed=records{3}; adaptive=records{4};
indices={detmax.selected; jia.discrete.indices; proposed.selectedIndices; adaptive.selectedIndices};
grams={gram(Jbar,indices{1}); jia.discrete.H; proposed.informationMatrix; adaptive.informationMatrix};
coords=cell(nr,1);
if ~isempty(opt.Q)
    for m=1:4, coords{m}=opt.Q(indices{m},:); end
end
if doRefine
    indices{5}=[];
    if isempty(jia.refined)
        grams{5}=[];
    else
        grams{5}=jia.refined.H; coords{5}=jia.refined.q;
    end
end
if tenStarts
    indices{nr}=records{5}.selected;
    grams{nr}=gram(Jbar,indices{nr});
    if ~isempty(opt.Q), coords{nr}=opt.Q(indices{nr},:); end
end
Rank=nan(nr,1); O1=Rank; O3=Rank; MinEig=Rank; DRel=Rank;
JiaFloor=Rank; JiaFloorMet=Rank;
JiaFloor(2)=jia.threshold; JiaFloorMet(2)=double(jia.discrete.feasible);
if doRefine
    JiaFloor(5)=jia.threshold;
    if ~isempty(jia.refined), JiaFloorMet(5)=double(jia.refined.feasible); end
end
for m=1:nr
    if isempty(grams{m}), continue; end
    H=grams{m}; H=(H+H')/2;
    s=sort(max(0,real(eig(H))));
    Rank(m)=sum(s>p*eps(1)*max(s(end),realmin));
    if Rank(m)==p
        MinEig(m)=s(1); O3(m)=sqrt(s(1));
        O1(m)=exp(mean(log(s))/2)/sqrt(Ns);
    else
        MinEig(m)=0; O3(m)=0; O1(m)=0;
    end
    A=chol(H+proposed.epsilon*eye(p));
    DRel(m)=exp(2*mean(log(diag(A)))-proposed.referenceDScore);
end
Seed=repmat(seed,nr,1);
Search_s=median(samples,1)';
report.table=table(Seed,method,Search_s,O1,O3,MinEig,DRel,Rank,JiaFloor,JiaFloorMet, ...
    'VariableNames',{'Seed','Method','Search_s','O1','O3','MinEig','DRel','Rank','JiaFloor','JiaFloorMet'});
report.timingSamples=array2table(samples,'VariableNames',cellstr(method'));
report.selectedIndices=indices; report.selectedQ=coords;
report.mitchell=detmax; report.jia=jia; report.proposed=proposed; report.adaptive=adaptive;
if tenStarts, report.mitchell10=records{5}; end
end

function [blocks,scale]=weightedPool(Jpool,W)
weighted=pagemtimes(W,Jpool);
rms=sqrt(sum(sum(weighted.^2,1),3)/size(Jpool,3));
scale=1./max(rms,1e-12);
blocks=weighted.*scale;
end

function H=gram(J,indices)
B=J(:,:,indices);
H=sum(pagemtimes(B,'transpose',B,'none'),3);
end
