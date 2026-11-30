function htm = convertNominalPoEToExtendedDH(xi_nom_vw, M_fixed)
if exist('POE2DH','file') ~= 2 || exist('vlog','file') ~= 2 || exist('DH','file') ~= 2
    error('POE2DH/vlog/DH functions are not available on the MATLAB path.');
end

n = size(xi_nom_vw,2);
if n ~= 6
    error('This implementation is configured for a 6-axis robot.');
end

xi_nom_wv = [xi_nom_vw(4:6,:); xi_nom_vw(1:3,:)];
xi_terminal_wv = vlog(M_fixed);
POE_par = [xi_nom_wv, xi_terminal_wv];

DHuni = POE2DH(POE_par);
if size(DHuni,1) ~= n+2
    error('Unexpected POE2DH output size.');
end

DHstd = DHuni(2:n+1,:);
Hbase = DH(DHuni(1,:),'std');
HtoolZ = DH([DHuni(n+2,1:2),0,0],'std');

Q0 = zeros(n,5);
Q0(1,:) = [0,0,DHstd(1,1),DHstd(1,2),0];
for k = 2:n
    Q0(k,:) = [DHstd(k-1,3),DHstd(k-1,4), ...
               DHstd(k,1),DHstd(k,2),0];
end

Htail = DH([0,0,DHstd(n,3),DHstd(n,4)],'std');
Htool = Htail * HtoolZ;

htm.Q0 = Q0;
htm.Hbase = Hbase;
htm.Htool = Htool;
htm.DHuni = DHuni;
htm.DHstd = DHstd;
htm.POE_par_wv = POE_par;
end

