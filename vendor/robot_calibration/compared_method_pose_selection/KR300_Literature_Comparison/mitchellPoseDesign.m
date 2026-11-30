function result = mitchellPoseDesign(Jpool,Ns,opt)
%MITCHELLPOSEDESIGN Mitchell (1974), section 2: block-data DETMAX.
% Jpool is the fixed, preweighted 6-by-p-by-Nc pool; poses do not repeat.
% r = mitchellPoseDesign(Jpool,40,Seed=42,Epsilon=4e-6);
% With Epsilon=NaN, use the published prior .005*sum(J_i'*J_i)/Nc.
% A supplied absolute Epsilon uses Epsilon*I for comparison on a common
% D objective. Random starts and distinct random direction choices follow
% the original publication; an optional Initial replaces the first start.
% The original failure-memory criterion compares determinant values.
arguments
    Jpool (:,:,:) double {mustBeFinite,mustBeReal}
    Ns (1,1) double {mustBeInteger,mustBePositive}
    opt.Seed (1,1) double {mustBeInteger,mustBeNonnegative} = 42
    opt.Initial (1,:) double {mustBeInteger,mustBePositive} = []
    opt.Epsilon (1,1) double = NaN
    opt.MaxExcursions (1,1) double {mustBeInteger,mustBeNonnegative} = 500
    opt.MaxExcursion (1,1) double {mustBeInteger,mustBePositive} = 6
    opt.NumStarts (1,1) double {mustBeInteger,mustBePositive} = 1
    opt.ImprovementTolerance (1,1) double {mustBeNonnegative,mustBeFinite} = 1e-10
end
clock = tic;
[q,p,nc] = size(Jpool);
assert(q==6 && p>0 && Ns<=nc,'Expected 6-by-p-by-Nc blocks with 1<=Ns<=Nc.');
assert(opt.MaxExcursion>=2,'Set MaxExcursion to at least two.');
assert(isempty(opt.Initial) || (numel(opt.Initial)==Ns && ...
    numel(unique(opt.Initial))==Ns && all(opt.Initial<=nc)), ...
    'Initial must contain Ns distinct indices in the pool.');
blocks = pagemtimes(Jpool,'transpose',Jpool,'none');
if isnan(opt.Epsilon)
    prior = 0.005*mean(blocks,3);
    [~,flag] = chol(0.5*(prior+prior'));
    assert(flag==0,'The published mixed prior requires a full-column-rank candidate pool.');
else
    assert(opt.Epsilon>0 && isfinite(opt.Epsilon),'Epsilon must be positive or NaN.');
    prior = opt.Epsilon*eye(p);
end
stream = RandStream('mt19937ar','Seed',opt.Seed);
result = struct('selected',[],'dScore',-Inf,'stoppingReason',"", ...
    'nExcursions',0,'nScores',0,'nSteps',0,'elapsed',0,'bestTry',0, ...
    'tries',struct([]));
for start = 1:opt.NumStarts
    if start==1 && ~isempty(opt.Initial)
        selected = sort(opt.Initial);
    else
        selected = sort(randperm(stream,nc,Ns));
    end
    initial = selected;
    current = denseScore(gramAt(blocks,selected,prior));
    failures = [];
    accepted = 0;
    localExcursions = 0;
    depthReached = 0;
    reason = "max_excursions";
    if Ns==nc
        reason = "only_design";
    else
        for excursion=1:opt.MaxExcursions
            localExcursions = localExcursions + 1;
            result.nExcursions = result.nExcursions + 1;
            active = false(1,nc);
            active(selected) = true;
            add = rand(stream)>=0.5;
            path = [];
            A = gramAt(blocks,selected,prior);
            while true
                if add
                    candidates = find(~active);
                else
                    candidates = find(active);
                end
                chosen = chooseBlock(Jpool,blocks,prior,A,active,candidates,add);
                result.nScores = result.nScores + numel(candidates);
                result.nSteps = result.nSteps + 1;
                active(chosen) = add;
                ids = find(active);
                deltaN = numel(ids)-Ns;
                depthReached = max(depthReached,abs(deltaN));
                A = gramAt(blocks,ids,prior);
                value = denseScore(A);
                if deltaN==0
                    if value>current+opt.ImprovementTolerance*max(1,abs(current))
                        current = value;
                        selected = ids;
                        accepted = accepted+1;
                        failures = [];
                    else
                        failures = [failures,path]; %#ok<AGROW>
                    end
                    break
                end
                if abs(deltaN)>=opt.MaxExcursion || isempty(ids) || numel(ids)==nc
                    reason = "excursion_size_bound";
                    break
                end
                path(end+1) = value; %#ok<AGROW>
                failed = any(abs(failures-value)<=128*eps*max(1,abs(value)));
                if failed
                    failures = [failures,path]; %#ok<AGROW>
                    path = [];
                    add = deltaN>0;
                else
                    add = deltaN<0;
                end
            end
            if reason=="excursion_size_bound"
                break
            end
        end
    end
    attempt = struct('initial',initial,'selected',selected,'dScore',current, ...
        'stoppingReason',reason,'nExcursions',localExcursions,'nAccepted',accepted, ...
        'maxDepthReached',depthReached);
    if start==1
        result.tries = attempt;
    else
        result.tries(start) = attempt;
    end
    if current>result.dScore
        result.dScore = current;
        result.selected = selected;
        result.bestTry = start;
        result.stoppingReason = reason;
    end
end
result.selectedIndices = result.selected;
result.elapsed = toc(clock);
end

function matrix = gramAt(blocks,ids,prior)
matrix = prior+sum(blocks(:,:,ids),3);
matrix = 0.5*(matrix+matrix');
end

function value = denseScore(A)
R = chol(A);
value = 2*mean(log(diag(R)));
end

function chosen = chooseBlock(J,blocks,prior,A,active,candidates,add)
[q,p,~] = size(J);
R = chol(A);
base = 2*mean(log(diag(R)));
% All candidates share one triangular solve for their six-row blocks.
V = reshape(permute(J(:,:,candidates),[2,1,3]),p,[]);
V = reshape(R'\V,p,q,[]);
sgn = 2*double(add)-1;
K = eye(q)+sgn*pagemtimes(V,'transpose',V,'none');
scores = zeros(size(candidates));
for j=1:numel(candidates)
    small = K(:,:,j);
    [T,flag] = chol(0.5*(small+small'));
    safe = flag==0;
    if safe && ~add
        lower = min(2*diag(small)-sum(abs(small),2));
        if lower<1e-8
            safe = rcond(T)^2>1e-8;
        end
    end
    if safe
        scores(j) = base+(2/p)*sum(log(diag(T)));
    else
        trial = active;
        trial(candidates(j)) = add;
        scores(j) = denseScore(gramAt(blocks,find(trial),prior));
    end
end
[~,k] = max(scores);
chosen = candidates(k);
end
