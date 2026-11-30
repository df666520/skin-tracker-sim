function plotPoseExchangeDiagnostics()
% Paired change produced by the final constrained exchange stage.
here = fileparts(mfilename('fullpath'));
src = fullfile(here,'results','weak_rho_4');
out = fullfile(fileparts(here),'work','pose_selection_figures');
if ~isfolder(out), mkdir(out); end
load(fullfile(src,'experiment.mat'),'opt');
t = readtable(fullfile(src,'method_trials.csv'),'TextType','string');
keys = {'NumSelected','Seed'};
d = sortrows(t(t.Method=="DOptExchange",:),keys);
w = sortrows(t(t.Method=="WeakSpectrum",:),keys);
assert(isequal(d(:,keys),w(:,keys)) && height(unique(w(:,keys)))==height(w));
p = w(:,keys);
p.EigenGainPct = 100*(w.MinEig./d.MinEig-1);
p.RetentionPct = 100*exp(w.DScore-d.DScore);
assert(all(abs(p.RetentionPct-100*w.DRetention)<1e-8));
p.PassesThreshold = p.RetentionPct>=100*opt.MinRetainedDGeomMean;
p.ReferenceTime_s = d.SelectionTime_sec;
p.ProposedTime_s = w.SelectionTime_sec;
p.AcceptedWeakSwaps = w.NumWeakSwaps;
s = groupsummary(p,'NumSelected',{'mean','std','min','max'},{'EigenGainPct','RetentionPct'});
assert(all(s.GroupCount==numel(opt.Seeds)) && height(s)==numel(opt.NumSelected));
writetable(p,fullfile(out,'exchange_trials.csv'));
writetable(s,fullfile(out,'exchange_summary.csv'));
f = figure('Visible','off','Color','white','Position',[100 100 940 390]);
layout = tiledlayout(f,1,2,'TileSpacing','compact','Padding','compact');
fields = ["EigenGainPct","RetentionPct"];
titles = ["(a) Weakest information direction","(b) Overall information retained"];
units = ["Minimum-eigenvalue gain (%)","D-optimal information retained (%)"];
for j=1:2
    ax=nexttile(layout); hold(ax,'on');
    field=fields(j);
    scatter(ax,p.NumSelected,p.(field),22,[0.61 0.69 0.75],'filled','DisplayName','Paired trial');
    plot(ax,s.NumSelected,s.("mean_"+field),'-o','LineWidth',1.6,'Color',[0.10 0.28 0.48], ...
        'MarkerFaceColor','white','DisplayName','Mean');
    if j==2
        yline(ax,100*opt.MinRetainedDGeomMean,'--','Color',[0.70 0.29 0.12],'DisplayName','Retention floor');
    else
        ylim(ax,[0 1.08*max(p.(field))]);
    end
    title(ax,titles(j)); ylabel(ax,units(j)); xlabel(ax,'Selected configurations');
    xticks(ax,s.NumSelected); xlim(ax,[min(s.NumSelected)-3 max(s.NumSelected)+3]);
    grid(ax,'on'); legend(ax,'Location','best','Box','off'); ax.FontSize=10;
end
base=fullfile(out,'exchange_gain_retention');
savefig(f,[base '.fig']); exportgraphics(f,[base '.png'],'Resolution',240);
exportgraphics(f,[base '.pdf'],'ContentType','vector'); close(f);
end
