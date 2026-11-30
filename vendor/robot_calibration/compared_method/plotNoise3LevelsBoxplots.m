function plotNoise3LevelsBoxplots(trialsCsv,outDir)
% PLOTNOISE3LEVELSBOXPLOTS
% Directly plot new three-noise trial-level results (M0--M4).
% No outlier dots; 1.5*IQR whiskers; linear Y from zero.
% Save editable .fig, 600 dpi .png and vector .svg.

assert(isfile(trialsCsv),'Trial CSV not found: %s',trialsCsv);
if nargin < 2 || isempty(outDir)
    outDir = fullfile(fileparts(trialsCsv),'paper_boxplots');
end
if ~isfolder(outDir),mkdir(outDir);end
T=readtable(trialsCsv,'TextType','string');
T.Method=strip(string(T.Method));
required={'Method','Seed','NoiseTrans_mm','NoiseRot_deg', ...
          'ValMeanPos_mm','ValMeanRot_deg'};
assert(all(ismember(required,T.Properties.VariableNames)), ...
    'The trial CSV does not have the required columns.');

levels=[0.02,0.01;0.10,0.03;0.50,0.05];
methods=["uncalibrated","handeye_only","handeye_then_kinematics", ...
         "mdh_point_icoa_free_y","poe_joint"];
labels={'M0: Uncalibrated','M1: Hand-Eye Only','M2: Sequential', ...
        'M3: MDH-ICOA','M4: Proposed'};
colors=[0.36 0.37 0.39;0.84 0.37 0.21;0.69 0.54 0.21; ...
        0.53 0.43 0.63;0.14 0.44 0.72];
metrics={'ValMeanPos_mm','ValMeanRot_deg'};
ylabels={'Validation position error (mm)', ...
         'Validation orientation error (deg)'};

fig=figure('Color','w','Position',[100,100,1320,520]);
layout=tiledlayout(fig,1,2,'TileSpacing','compact','Padding','compact');
for m=1:2
    ax=nexttile(layout,m);hold(ax,'on');
    set(ax,'Color','w','FontName','Times New Roman','FontSize',11, ...
        'LineWidth',0.9,'TickDir','out','Box','on','YScale','linear', ...
        'XGrid','off','YGrid','on','GridColor',[0.8 0.8 0.8], ...
        'GridAlpha',0.5);
    for k=1:2
        xline(ax,k+0.5,'-','Color',[0.82 0.82 0.82], ...
            'LineWidth',0.75,'HandleVisibility','off');
    end
    upperVisible=[];
    offsets=linspace(-0.35,0.35,numel(methods));
    boxWidth=0.13;
    for k=1:3
        nm=abs(T.NoiseTrans_mm-levels(k,1))<1e-9 & ...
           abs(T.NoiseRot_deg-levels(k,2))<1e-9;
        for j=1:numel(methods)
            take=nm & T.Method==methods(j);
            v=T.(metrics{m})(take);
            v=v(isfinite(v));
            assert(numel(v)==10, ...
                'Expected 10 trials for %s at noise %.3g / %.3g; got %d.', ...
                char(methods(j)),levels(k,1),levels(k,2),numel(v));
            upperVisible(end+1)=drawBox(ax,k+offsets(j),v, ...
                colors(j,:),boxWidth); %#ok<AGROW>
        end
    end
    xlim(ax,[0.5 3.5]);
    xticks(ax,1:3);
    xticklabels(ax,{'0.02 / 0.01','0.10 / 0.03','0.50 / 0.05'});
    xlabel(ax,'Measurement noise level (mm / deg)','FontSize',11);
    ylabel(ax,ylabels{m},'FontSize',11);
    ylim(ax,[0,1.12*max(max(upperVisible),eps)]);
    if m==1
        title(ax,'(a) Position error','FontWeight','normal');
    else
        title(ax,'(b) Orientation error','FontWeight','normal');
    end
end
ax=nexttile(layout,2);
proxy=gobjects(numel(methods),1);
for j=1:numel(methods)
    proxy(j)=plot(ax,nan,nan,'s','LineStyle','none', ...
        'MarkerSize',8,'LineWidth',1.3, ...
        'Color',colors(j,:), ...
        'MarkerFaceColor',mixWhite(colors(j,:),0.76));
end
leg=legend(ax,proxy,labels,'Orientation','horizontal', ...
           'Box','off','FontSize',10);
leg.Layout.Tile='south';

stem=fullfile(outDir,'Fig_noise_new3levels_boxplots');
savefig(fig,[stem '.fig']);
try
    exportgraphics(fig,[stem '.png'],'Resolution',600);
catch
    print(fig,[stem '.png'],'-dpng','-r600');
end
try
    set(fig,'Renderer','painters');
    print(fig,[stem '.svg'],'-dsvg','-painters');
catch ME
    warning('SVG could not be saved: %s. FIG and PNG are available.',ME.message);
end
close(fig);
fprintf('Saved noise boxplots: %s.[fig/png/svg]\n',stem);
end

function high=drawBox(ax,x,v,c,w)
v=sort(v(:));
q1=localQuantile(v,0.25);
med=localQuantile(v,0.50);
q3=localQuantile(v,0.75);
IQR=q3-q1;
inside=v(v>=q1-1.5*IQR & v<=q3+1.5*IQR);
if isempty(inside),inside=v;end
low=min(inside);high=max(inside);
plot(ax,[x x],[low q1],'-','Color',c,'LineWidth',1);
plot(ax,[x x],[q3 high],'-','Color',c,'LineWidth',1);
plot(ax,x+[-w/4 w/4],[low low],'-','Color',c,'LineWidth',1);
plot(ax,x+[-w/4 w/4],[high high],'-','Color',c,'LineWidth',1);
patch(ax,x+[-w/2 w/2 w/2 -w/2],[q1 q1 q3 q3], ...
    mixWhite(c,0.78),'EdgeColor',c,'LineWidth',1.35);
plot(ax,x+[-w/2 w/2],[med med],'-','Color',c,'LineWidth',2);
% Outlier markers intentionally NOT drawn. Original values are not removed.
end

function q=localQuantile(v,p)
n=numel(v);
if n==1,q=v(1);return;end
h=1+(n-1)*p;
i=floor(h);
j=min(i+1,n);
q=v(i)+(h-i)*(v(j)-v(i));
end

function mixed=mixWhite(c,w)
mixed=(1-w)*c+w*[1 1 1];
end
