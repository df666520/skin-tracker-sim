function plotPaperPoseSelection()
% Regenerate paper figures from paired trials and saved selection indices.
here = fileparts(mfilename('fullpath'));
root = fileparts(here);
addpath(here,fullfile(root,'compared_method'),fullfile(root,'KR300_joint_handeye_simulation'), ...
    fullfile(root,'KR300_method_comparison','KR300_lambda_strategy_validation_v6'));
out = fullfile(root,'work','pose_selection_figures');
if ~isfolder(out), mkdir(out); end
src = fullfile(here,'results','weak_rho_4');
load(fullfile(src,'experiment.mat'),'opt','cfg');
t = readtable(fullfile(src,'method_trials.csv'),'TextType','string');
methods = ["Random","DOptGreedy","WeakSpectrum"];
labels = ["Random sampling","Greedy-Opt","Proposed"];
c = [0.42 0.44 0.47;0.12 0.27 0.55;0.81 0.29 0.10];
marks = ["o","s","d"];
t=t(ismember(t.Method,methods),:);
assert(all(t.Rank==t.ParameterDim) && all(t.ParameterDim==30));
t.GainBound=1./sqrt(t.MinEig);
assert(max(abs(t.GainBound.*t.MinSingularValue-1))<1e-10);
summary=groupsummary(t,{'NumSelected','Method'},{'mean','std'}, ...
    {'MinEig','GainBound','DScore','Rank','Pos_mm','Rot_deg'});
assert(height(summary)==18 && all(summary.GroupCount==10));
for m=1:numel(methods)
    summary.Method(summary.Method==methods(m))=labels(m);
end
writetable(summary,fullfile(out,'selection_summary.csv'));
f = figure('Visible','off','Color','white','Position',[50 50 980 440]);
tiles = tiledlayout(f,1,2,'TileSpacing','compact','Padding','compact');
metrics = ["Pos_mm","Rot_deg"];
units = ["Mean position error (mm)","Mean orientation error (deg)"];
panelTitles = ["(a) Target position","(b) Target orientation"];
for j = 1:2
    ax = nexttile(tiles); hold(ax,'on');
    for m = 1:numel(methods)
        s = groupsummary(t(t.Method==methods(m),:),'NumSelected','mean',metrics(j));
        plot(ax,s.NumSelected,s.("mean_"+metrics(j)),'Color',c(m,:),'Marker',marks(m), ...
            'LineWidth',1.6,'DisplayName',labels(m));
    end
    grid(ax,'on'); xlabel(ax,'Selected configurations'); ylabel(ax,units(j));
    title(ax,panelTitles(j));
end
lg=legend(ax,'NumColumns',3,'Box','off'); lg.Layout.Tile='south';
saveFigure(f,out,'validation');
plotPoseExchangeDiagnostics();

% Replay the first trial and confirm the reconstructed pool reproduces the saved choices.
seed=opt.Seeds(1); n=40;
cfg.solver.mode="none";
r=runJointHandeyeCase(cfg,seed,@estimateNominalAXYB);
check=runJointHandeyeCase(cfg,seed,@estimateNominalAXYB,@(J)selectWeakSpectrumPoseSet(J,n, ...
    MaxPasses=opt.MaxPasses,MinRetainedDGeomMean=opt.MinRetainedDGeomMean, ...
    Weighting=opt.Weighting,ColumnNormalize=opt.ColumnNormalize,CharacteristicLength=cfg.characteristicLength));
ids=@(name) sscanf(erase(t.SelectedIDs(t.Seed==seed & t.NumSelected==n & t.Method==name),["[","]"]),'%d')';
ri=ids("Random"); di=ids("DOptGreedy"); wi=ids("WeakSpectrum");
assert(isequal(sort(check.selection.initialIndices(:)),sort(di(:))));
assert(isequal(check.selection.selectedIndices(:),wi(:)) && isequal(r.qCal(wi,:),check.qCal));
P=zeros(opt.NumCandidates,3); U=P;
for i=1:opt.NumCandidates
    B=r.Y_true*r.Bcal_true(:,:,i); % true target pose in robot base frame
    P(i,:)=B(1:3,4)'/1000; U(i,:)=B(1:3,3)';
end
f=figure('Visible','off','Color','white','Position',[50 50 1300 460]);
tiles=tiledlayout(f,1,3,'TileSpacing','compact','Padding','compact');
sets={ri,di,wi}; titles=["(a) Random","(b) Greedy-Opt","(c) Proposed"];
for j=1:3
    ax=nexttile(tiles); hold(ax,'on');
    scatter3(ax,P(:,1),P(:,2),P(:,3),8,[.80 .81 .82],'filled');
    if j==1
        drawSet(ax,P,U,sets{j},c(1,:),'o');
    else
        drawSet(ax,P,U,intersect(di,wi),[.32 .35 .38],'o');
        drawSet(ax,P,U,setdiff(sets{j},intersect(di,wi)),c(j,:),'d');
    end
    view(ax,-38,23); axis(ax,'equal'); grid(ax,'on');
    xlabel(ax,'x (m)'); ylabel(ax,'y (m)'); zlabel(ax,'z (m)'); title(ax,titles(j));
    xlim(ax,[min(P(:,1))-.25 max(P(:,1))+.25]); ylim(ax,[min(P(:,2))-.25 max(P(:,2))+.25]); zlim(ax,[min(P(:,3))-.25 max(P(:,3))+.25]);
end
fprintf('Spatial example: seed %d, N=%d, shared=%d, D-only=%s, proposed-only=%s\n', ...
 seed,n,numel(intersect(di,wi)),mat2str(setdiff(di,wi)),mat2str(setdiff(wi,di)));
saveFigure(f,out,'workspace');
end

function drawSet(ax,P,U,idx,color,marker)
scatter3(ax,P(idx,1),P(idx,2),P(idx,3),35,color,marker,'filled');
v=0.22*U(idx,:);
quiver3(ax,P(idx,1),P(idx,2),P(idx,3),v(:,1),v(:,2),v(:,3),0,'Color',color,'LineWidth',1.2,'MaxHeadSize',.7);
end

function saveFigure(f,folder,name)
set(findall(f,'Type','axes'),'FontName','Arial','FontSize',11);
savefig(f,fullfile(folder,[name '.fig']));
exportgraphics(f,fullfile(folder,[name '.png']),'Resolution',240);
exportgraphics(f,fullfile(folder,[name '.pdf']),'ContentType','vector'); close(f);
end
