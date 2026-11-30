function result = jiaPoseDesign(Jbar,Ns,seed,options)
%JIAPOSEDESIGN Jia et al. (2018) Sections 3.3-4.2, common fixed-budget form.
%   r = jiaPoseDesign(Jbar,Ns,42) uses the given finite rows-by-p-by-Nc
%   Jacobian pool. r.discrete contains indices, H, O1, O3 and feasibility.
%   With options.Q (Nc-by-d), .limits (d-by-2), .delta (positive scalar
%   or length-d), and .jacobianFcn (K-by-d -> rows-by-p-by-K), the eq. (30)
%   coordinate refinement returns r.refined.q in the input angle units.
%   The caller must use the same weights and column scales at new poses.
%   Both .seconds fields include the threshold, seeding and exchange stages.
%   Options: nMax=min(Nc,max(50,2*Ns)), plateauN=[], repeats=3,
%   maxPasses=Inf, shrinkK=1, greedyEval="low_rank". Use "spectral" for
%   the original dense greedy O1 scoring. Three restarts and one refinement per
%   coordinate are explicit settings where the paper gives no number.
%   The paper reads the plateau visually. Supply plateauN from such a
%   reading or use the budget Ns as the start of the plotted O1 tail.
if nargin<4 || isempty(options), options=struct; end
if nargin<3 || isempty(seed), seed=42; end
timer=tic;
[q,p,Nc]=size(Jbar);
validateattributes(Jbar,{'double'},{'real','finite','nonempty'});
nL=ceil(p/q);
validateattributes(Ns,{'numeric'},{'scalar','integer','>=',nL,'<=',Nc});
nMax=option('nMax',min(Nc,max(50,2*Ns)));
plateauN=option('plateauN',[]); tailStart=plateauN;
thresholdMode='visual_plateau';
if isempty(tailStart), tailStart=Ns; thresholdMode='fixed_budget'; end
validateattributes(nMax,{'numeric'},{'scalar','integer','>=',tailStart,'<=',Nc});
validateattributes(tailStart,{'numeric'},{'scalar','integer','>=',nL,'<=',nMax});
repeats=option('repeats',3); K=option('shrinkK',1); cap=option('maxPasses',Inf);
validateattributes(repeats,{'numeric'},{'scalar','integer','positive'});
validateattributes(K,{'numeric'},{'scalar','integer','nonnegative'});
assert(isscalar(cap) && cap>=0 && (isinf(cap)||fix(cap)==cap),'Invalid maxPasses.');
poolQ=option('Q',[]); callback=option('jacobianFcn',[]);
feasibleAt=option('feasibleFcn',[]);
if ~isempty(poolQ)
    validateattributes(poolQ,{'numeric'},{'2d','real','finite','nrows',Nc});
end
stream=RandStream('mt19937ar','Seed',seed);
greedyEval=string(option('greedyEval','low_rank'));
assert(isscalar(greedyEval) && any(greedyEval==["low_rank","spectral"]),'Invalid greedyEval.');
G=pagemtimes(Jbar,'transpose',Jbar,'none');
poseNorm2=reshape(sum(sum(Jbar.^2,1),2),1,[]);
counts=struct('seedCandidates',0,'seedDenseScores',0,'seedBaseChol',0,'seedSmallChol',0, ...
    'scoredSets',0,'callbackBatches',0,'uniqueNewJacobians',0, ...
    'providedJacobians',Nc,'shrinkTrials',0,'shrinkFullScores',0,'shrinkAccepted',0);
curveN=(nL:nMax)'; curveO1=zeros(size(curveN));
for a=1:numel(curveN)
    n=curveN(a); poolIds=randperm(stream,Nc,n);
    curveO1(a)=rankScores(sum(G(:,:,poolIds),3),n);
end
threshold=mean(curveO1(curveN>=tailStart));
slack=32*eps(1)*max(threshold,realmin);
t1=toc(timer); best1=-Inf;
for restart=1:repeats
    ids=randperm(stream,Nc,nL);
    H=sum(G(:,:,ids),3); available=true(1,Nc); available(ids)=false;
    while numel(ids)<Ns
        free=find(available);
        exactIds=free;
        counts.seedCandidates=counts.seedCandidates+numel(free);
        if greedyEval=="low_rank"
            [keep,nSmall]=seedContenders(H,Jbar(:,:,free),poseNorm2(free));
            exactIds=free(keep);
            counts.seedBaseChol=counts.seedBaseChol+1;
            counts.seedSmallChol=counts.seedSmallChol+nSmall;
        end
        counts.scoredSets=counts.scoredSets+numel(free)-numel(exactIds);
        counts.seedDenseScores=counts.seedDenseScores+numel(exactIds);
        o1=rankScores(H+G(:,:,exactIds),numel(ids)+1);
        [~,j]=max(o1); chosen=exactIds(j);
        ids(end+1)=chosen; available(chosen)=false; H=H+G(:,:,chosen);
    end
    o1=rankScores(H,Ns);
    if o1>best1, best1=o1; initial=ids; end
end
t2=toc(timer);
selected=initial; H=sum(G(:,:,selected),3);
history=zeros(0,2); passes=0; stop='fixed_pool_exhausted';
while Ns<Nc
    if passes>=cap, stop='pass_limit'; break; end
    passes=passes+1;
    available=true(1,Nc); available(selected)=false; free=find(available);
    [a1,a3]=rankScores(H+G(:,:,free),Ns+1); ok=eligible(a1);
    if ~any(ok), stop='no_feasible_add'; break; end
    a3(~ok)=-Inf; [~,j]=max(a3); added=free(j);
    [r1,r3]=rankScores((H+G(:,:,added))-G(:,:,selected),Ns);
    [base1,base3]=rankScores(H,Ns); ok=eligible(r1);
    if ~any(ok)
        if eligible(base1), stop='addition_removed'; else, stop='no_feasible_remove'; end
        break
    end
    r3(~ok)=-Inf; [value,j]=max(r3);
    tie=32*eps(1)*max([value,base3,realmin]);
    if eligible(base1) && value<=base3+tie, stop='addition_removed'; break; end
    history(end+1,:)=[selected(j),added]; selected(j)=added;
    H=sum(G(:,:,selected),3);
end
t3=toc(timer);
selectedQ=[]; if ~isempty(poolQ), selectedQ=poolQ(selected,:); end
discrete=record(H,selectedQ,selected,t3); refined=[];
if ~isempty(callback) && K>0 && discrete.feasible
    assert(~isempty(poolQ),'Q is required for refinement.');
    d=size(poolQ,2); lim=option('limits',[]); width=option('delta',[]);
    if isscalar(width), width=repmat(width,1,d); end
    width=width(:)';
    assert(isequal(size(lim),[d,2]) && all(isfinite(lim(:))) && ...
        all(lim(:,1)<lim(:,2)) && numel(width)==d && all(isfinite(width)&width>0), ...
        'Provide d-by-2 limits and positive angular grid width delta.');
    assert(all(all(poolQ>=lim(:,1)' & poolQ<=lim(:,2)')),'Q outside limits.');
    curr=selectedQ; blocks=Jbar(:,:,selected); visits=zeros(Ns,d);
    knownQ=poolQ; knownJ=Jbar;
    while any(visits(:)<K)
        [joint,owner]=find(visits'<K);
        m=numel(joint); grids=zeros(11*m,d);
        rowOwner=repelem(owner,11);
        for c=1:m
            i=owner(c); j=joint(c); span=width(j)/2^(visits(i,j)+1);
            lo=max(lim(j,1),curr(i,j)-span); hi=min(lim(j,2),curr(i,j)+span);
            at=(c-1)*11+(1:11);
            grids(at,:)=repmat(curr(i,:),11,1); grids(at,j)=linspace(lo,hi,11)';
        end
        permitted=true(size(grids,1),1);
        if ~isempty(feasibleAt)
            permitted=feasibleAt(grids);
            assert(islogical(permitted) && isvector(permitted) && numel(permitted)==size(grids,1), ...
                'feasibleFcn must return one logical value for each input pose.');
            permitted=permitted(:);
        end
        [exists,idx]=ismember(grids,knownQ,'rows');
        needed=permitted & ~exists;
        idx(~permitted)=1; % Placeholder for excluded pages; never scored.
        if any(needed)
            [addedQ,~,which]=unique(grids(needed,:),'rows'); oldCount=size(knownQ,1);
            addedJ=callback(addedQ);
            assert(size(addedJ,1)==q && size(addedJ,2)==p && ...
                size(addedJ,3)==size(addedQ,1) && all(isfinite(addedJ(:))), ...
                'jacobianFcn returned invalid dimensions or values.');
            knownQ=[knownQ;addedQ]; knownJ=cat(3,knownJ,addedJ);
            idx(needed)=oldCount+which;
            counts.callbackBatches=counts.callbackBatches+1;
            counts.uniqueNewJacobians=counts.uniqueNewJacobians+size(addedQ,1);
        end
        allowed=permitted & ~ismember(grids,curr,'rows');
        [V,lams]=eig(.5*(H+H'),'vector'); [lams,ord]=sort(real(lams));
        current=sqrt(max(0,lams(1))); U=V(:,ord(1:min(2,p)));
        newBlocks=knownJ(:,:,idx); z=pagemtimes(newBlocks,U); oldZ=pagemtimes(blocks,U);
        zz=pagemtimes(z,'transpose',z,'none'); zz0=pagemtimes(oldZ,'transpose',oldZ,'none');
        ritz=(U'*H*U)+zz-zz0(:,:,rowOwner);
        a=reshape(ritz(1,1,:),[],1);
        if p==1, upper=a; else
            b=reshape(ritz(2,2,:),[],1); cross=reshape(ritz(1,2,:),[],1);
            upper=.5*(a+b)-hypot(.5*(a-b),cross);
        end
        scale=norm(H,'fro')+max(reshape(sum(sum(newBlocks.^2,1),2),[],1)) ...
            +max(reshape(sum(sum(blocks.^2,1),2),[],1));
        guard=256*(p+q+4)*eps(max(1,scale));
        upper=sqrt(max(0,upper)+guard);
        usable=find(allowed & upper>=current); [~,order]=sort(upper(usable),'descend');
        best=current; chosen=0;
        counts.shrinkTrials=counts.shrinkTrials+numel(upper);
        for aidx=order(:)'
            at=usable(aidx);
            if upper(at)<best, break; end
            i=rowOwner(at); B=newBlocks(:,:,at); old=blocks(:,:,i);
            [o1,o3]=rankScores((H-old'*old)+B'*B,Ns);
            counts.shrinkFullScores=counts.shrinkFullScores+1;
            if eligible(o1) && (o3>best || (chosen~=0 && o3==best && at<chosen))
                chosen=at; best=o3;
            end
        end
        tie=32*eps(1)*max([best,current,realmin]);
        if chosen==0 || best<=current+tie
            if K==1, visits(:)=1; break; end
            visits(owner(1),joint(1))=visits(owner(1),joint(1))+1;
        else
            c=ceil(chosen/11); i=owner(c); j=joint(c);
            curr(i,:)=grids(chosen,:); blocks(:,:,i)=newBlocks(:,:,chosen);
            H=sum(pagemtimes(blocks,'transpose',blocks,'none'),3);
            visits(i,j)=visits(i,j)+1;
            counts.shrinkAccepted=counts.shrinkAccepted+1;
        end
    end
    refined=record(H,curr,[],toc(timer)); refined.baseIndices=selected;
    refined.coordinateVisits=visits;
end
elapsed=toc(timer); shrink=0;
if ~isempty(refined)
    shrink=elapsed-t3; shrinkStatus='complete';
elseif isempty(callback) || K==0
    shrinkStatus='disabled_or_no_callback';
else
    shrinkStatus='discrete_floor_unmet';
end
result=struct('discrete',discrete,'refined',refined,'initialIndices',initial, ...
    'history',history,'threshold',threshold,'curveN',curveN,'curveO1',curveO1, ...
    'plateauN',plateauN,'thresholdStartN',tailStart,'thresholdMode',thresholdMode, ...
    'exchangeStop',stop,'exchangePasses',passes,'greedyEval',greedyEval,'shrinkStatus',shrinkStatus,'counts',counts, ...
    'timing',struct('plateau',t1,'initialization',t2-t1,'exchange',t3-t2, ...
    'shrink',shrink,'total',elapsed));
    function val=option(key,default)
        if isfield(options,key), val=options.(key); else, val=default; end
    end
    function yes=eligible(o1)
        yes=o1>0 & o1>=threshold-slack;
    end
    function [o1,o3]=rankScores(A,n)
        counts.scoredSets=counts.scoredSets+size(A,3);
        [o1,o3]=computeJiaScores(A,n,q,p);
    end
    function s=record(A,coordinates,indices,seconds)
        [o1,o3]=rankScores(A,Ns);
        s=struct('H',A,'q',coordinates,'indices',indices,'O1',o1,'O3',o3, ...
            'feasible',eligible(o1),'seconds',seconds);
    end
end


function [o1,o3]=computeJiaScores(A,n,q,p)
m=size(A,3); o1=zeros(1,m); o3=zeros(1,m);
if n*q<p, return; end
for h=1:m
    T=A(:,:,h); vals=sort(real(eig(.5*(T+T'))));
    if vals(1)>p*eps(1)*max(vals(end),realmin)
        o1(h)=exp(.5*mean(log(vals)))/sqrt(n);
        o3(h)=sqrt(vals(1));
    end
end
end

function [keep,nSmall]=seedContenders(H,blocks,norm2)
% Relative log O1 is logdet(I_q+J*H^{-1}*J')/(2p). The common cardinality
% and determinant of the base cancel. Rank-sensitive or close comparisons
% go through the original dense spectral scorer in the original order.
[q,p,n]=size(blocks);
keep=true(1,n); nSmall=0; I=eye(p);
[R,flag]=chol(.5*(H+H'));
if flag~=0, return; end
invBound=norm(R\I,'fro')^2;
condScale=(norm(H,'fro')+norm2).*invBound;
factors=128*(p+q+4)*eps(1).*max(1,condScale);
ok=find(isfinite(factors)&factors<.001&p*eps(1)*condScale<.01);
if isempty(ok), return; end
rows=reshape(permute(blocks(:,:,ok),[2 1 3]),p,[]);
z=reshape(R'\rows,p,q,[]);
grams=pagemtimes(z,'transpose',z,'none');
gain=nan(size(ok)); Iq=eye(q);
for k=1:numel(ok)
    small=grams(:,:,k); nSmall=nSmall+1;
    if any(~isfinite(small(:))), continue; end
    [C,fl]=chol(Iq+.5*(small+small'));
    if fl==0, gain(k)=sum(log(diag(C)))/p; end
end
margin=factors(ok).*(1+abs(gain))+64*eps(1).*max(1,abs(gain));
finite=isfinite(gain)&isfinite(margin);
if ~any(finite), return; end
cutoff=max(gain(finite)-margin(finite));
keep(ok(finite))=gain(finite)+margin(finite)>=cutoff;
end
