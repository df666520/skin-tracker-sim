%% Geometric illustration of D-opt, E-opt and enhanced D-opt
clear; clc; close all;

% Each row contains three principal semi-axis lengths (a,b,c).
% Illustrative values only, not experimental calibration data.
A = [4.00  2.00  1.00; ...   % D-opt
     1.85  1.85  1.85; ...   % E-opt
     2.60  2.00  1.50];      % Enhanced D-opt

C = [0.35 0.44 0.57; ...     % Blue gray
     0.88 0.40 0.08; ...     % Orange
     0.05 0.52 0.44];        % Teal

names = {'D-optimality', 'E-optimality', 'Enhanced D-optimality'};
descriptions = {'Maximum volume', ...
                'Maximum shortest semi-axis', ...
                'Volume-constrained enhancement'};

V = (4*pi/3)*prod(A,2);
amin = min(A,[],2);
retention = V/V(1);

fig = figure('Color','w','Units','pixels', ...
             'Position',[100 100 1320 490]);

for k = 1:3
    left = 0.025 + (k-1)*0.325;
    ax = axes('Parent',fig,'Position',[left 0.20 0.30 0.69]);
    hold(ax,'on');
    a = A(k,1); b = A(k,2); c = A(k,3);

    % Three reference coordinate axes.
    L = 4.25;
    plot3(ax,[-L L],[0 0],[0 0],'--','Color',[0.78 0.78 0.78]);
    plot3(ax,[0 0],[-L L],[0 0],'--','Color',[0.78 0.78 0.78]);
    plot3(ax,[0 0],[0 0],[-L L],'--','Color',[0.78 0.78 0.78]);

    % Plot the three-dimensional information ellipsoid.
    [x,y,z] = ellipsoid(0,0,0,a,b,c,80);
    surf(ax,x,y,z,'FaceColor',C(k,:), ...
         'FaceAlpha',0.48,'EdgeColor','none', ...
         'FaceLighting','gouraud','AmbientStrength',0.65);

    % Principal section contours of the current ellipsoid.
    drawSections(ax,A(k,:),C(k,:),'-',1.15);

    % Overlay the D-optimal reference on the third panel.
    if k == 3
        drawSections(ax,A(1,:),C(1,:),'--',1.2);
    end

    % All example ellipsoids have a shortest semi-axis along z.
    quiver3(ax,0,0,0,0,0,c,0,'Color',C(k,:), ...
            'LineWidth',2.1,'MaxHeadSize',0.45);
    plot3(ax,0,0,0,'.','Color',C(k,:),'MarkerSize',16);
    text(ax,0,0,c+0.28,sprintf('a_{min} = %.2f',amin(k)), ...
         'FontName','Times New Roman','FontSize',12, ...
         'FontWeight','bold','Color',C(k,:), ...
         'HorizontalAlignment','left','Interpreter','tex');

    % Identical scales and camera settings are essential for comparison.
    axis(ax,'equal');
    axis(ax,[-4.5 4.5 -4.5 4.5 -4.5 4.5]);
    axis(ax,'vis3d');
    ax.Projection = 'orthographic';
    view(ax,35,22);
    camlight(ax,'headlight');
    lighting(ax,'gouraud');
    axis(ax,'off');

    title(ax,names{k},'FontName','Times New Roman', ...
          'FontSize',17,'FontWeight','bold');

    % Caption outside the axes; does not change the data scale.
    caption = {descriptions{k}, ...
               sprintf('V = %.2f,  a_{min} = %.2f',V(k),amin(k))};
    if k == 3
        caption{end+1} = sprintf('Volume retained: %.1f%%',100*retention(k));
        caption{end+1} = 'Dashed curves: D-optimal reference';
    end
    annotation(fig,'textbox',[left 0.025 0.30 0.16], ...
        'String',caption,'EdgeColor','none', ...
        'HorizontalAlignment','center','VerticalAlignment','middle', ...
        'FontName','Times New Roman','FontSize',12,'Interpreter','tex');
end

% Numerical summary.
T = table(names(:),A(:,1),A(:,2),A(:,3),amin,V,100*retention, ...
    'VariableNames',{'Method','a','b','c','ShortestAxis','Volume','RetainedPercent'});
disp(T);

% Export a high-resolution figure for the manuscript.
exportgraphics(fig,'information_ellipsoids.png','Resolution',600);
% Optional PDF export (transparent surfaces may be rasterized):
% exportgraphics(fig,'information_ellipsoids.pdf','ContentType','vector');

%% Local function: three principal section curves
function drawSections(ax,rgbAxes,color,style,lw)
    t = linspace(0,2*pi,361);
    a = rgbAxes(1); b = rgbAxes(2); c = rgbAxes(3);
    z0 = zeros(size(t));
    plot3(ax,a*cos(t),b*sin(t),z0,style,'Color',color,'LineWidth',lw);
    plot3(ax,a*cos(t),z0,c*sin(t),style,'Color',color,'LineWidth',lw);
    plot3(ax,z0,b*cos(t),c*sin(t),style,'Color',color,'LineWidth',lw);
end
