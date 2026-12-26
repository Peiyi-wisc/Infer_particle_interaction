% 1d kernel inference forward simulation

clear; clc

%% basis functions:
K = 3;
w0 = @(r) psi_laguerre_odd_n012(0, 2, r);
w1 = @(r) psi_laguerre_odd_n012(1, 2, r);
w2 = @(r) psi_laguerre_odd_n012(2, 2, r);

w_basis = cell(K,1); alpha = 2;
w_basis{1} = @(r) psi_laguerre_odd_n012(0, alpha, r);
w_basis{2} = @(r) psi_laguerre_odd_n012(1, alpha, r);
w_basis{3} = @(r) psi_laguerre_odd_n012(2, alpha, r);
 
gradw_basis = cell(K,1);
gradw_basis{1} = @(r) dpsi_laguerre_odd_n012(0,alpha,r);
gradw_basis{2} = @(r) dpsi_laguerre_odd_n012(1,alpha,r);
gradw_basis{3} = @(r) dpsi_laguerre_odd_n012(2,alpha,r);

% measurements:
nu    = @(x) 0.5*x.*x; gradnu = @(x) x;

% true solution
L = 40; Nr = 2001; r_vec = linspace(-L/2, L/2, Nr).'; 
atrue = [0.4; 0.5; 0.8];
w_true = @(r) combine_basis(r, atrue', w_basis);  wmax = max(abs(w_true(r_vec)));

%% reference solution:
Nx = 5001; 
L= 8; dx = L / (Nx-1); x  = linspace(-L/2, L/2, Nx)';
wx = ones(Nx,1); wx(1)=0.5; wx(end)=0.5; wx = dx*wx;

R = x - x.'; W = w_true(R);  % Nx-by-Nx matrix of distances r = x_i - x_j

CFL = 0.5;
if wmax < 1e-14
        dt = 1e-3; 
else
        dt = CFL * dx / wmax; 
end
T = 5.0;
Nt = ceil(T/dt)+1; wt = ones(Nt,1); wt(1)=0.5; wt(end)=0.5; wt = wt*dt;
t_seq = linspace(0, T, Nt).';

% initial condition
mollify_ini_f0 = @(x) 0.5/sqrt(2*pi*0.01)*(exp(-(x-2.25).^2/(2*0.01))) + ...
0.5/sqrt(2*pi*0.01)*(exp(-(x+2.25).^2/(2*0.01))); 

fin = mollify_ini_f0(x);

f_hist = forward_fvlasov(x, wx, W, fin, t_seq);
fT = f_hist(:,end);
% nu_true = (nu(x).*fT)'*wx;

%% Plot distributions in time
% movement of the centers:
cl = linspace(-2.25, -1.9, Nt); cr = linspace(2.25, 1.9, Nt);
[tt, xx] = meshgrid(t_seq, x);

figure(335); hold on
surf(xx, tt, f_hist); shading interp;
z_height = max(f_hist(:)) * 1.1;  % 10% above max value
plot3(cl, t_seq, z_height * ones(size(t_seq)), 'r--', 'LineWidth', 1.5);
plot3(cr, t_seq, z_height * ones(size(t_seq)), 'r--', 'LineWidth', 1.5);
xlabel('$x$','interpreter','latex'); ylabel('$t$','interpreter','latex');
view(2);
fontsize(gcf, 20, "points")
c = colorbar; c.Label.String='$f^{\ast}(t,x)$'; c.Label.Interpreter='latex';
hold off

%% helper functions
function val = combine_basis(r, a_vec, w_basis)
% r: variable; % a_vec: cofficient vector, K*1
% w_basis: cell array of function handles w_basis{k}(r)
    val = zeros(size(r));
    for j = 1:numel(a_vec)
        val = val + a_vec(j) .* w_basis{j}(r);
    end
end

function psi = psi_laguerre_odd_n012(n, alpha, x)
% psi_n^{(alpha)}(x) for n = 0,1,2
% psi_n(x) = sign(x) * c_n * |x|^(alpha/2) * exp(-|x|/2) * L_n^{(alpha)}(|x|)
    z = abs(x); s = sign(x); s(z==0) = 0;  % enforce oddness at 0

    % Normalization constants:
    c0 = sqrt(1 / gamma(alpha + 1));
    c1 = sqrt(1 / gamma(alpha + 2));
    c2 = sqrt(2 / gamma(alpha + 3));

    % Base envelope
    env = (z.^(alpha/2)) .* exp(-z/2);

    % L_n^{(alpha)}(z) closed forms
    switch n
        case 0
            Ln = 1;
            c  = c0;
        case 1
            Ln = -z + (alpha + 1);
            c  = c1;
        case 2
            Ln = 0.5*( z.^2 - 2*(alpha+2)*z + (alpha+1)*(alpha+2) );
            c  = c2;
    end
    psi = s .* c .* env .* Ln;
end

function dpsi = dpsi_laguerre_odd_n012(n, alpha, x)
% Derivative of psi_n^{(alpha)} for n = 0,1,2
    if alpha <= -1
        error('alpha must be > -1.');
    end
    if ~ismember(n, [0 1 2])
        error('This function only supports n = 0, 1, 2.');
    end
    z = abs(x);

    % Normalization constants
    c0 = sqrt(1 / gamma(alpha + 1));
    c1 = sqrt(1 / gamma(alpha + 2));
    c2 = sqrt(2 / gamma(alpha + 3));

    env = (z.^(alpha/2)) .* exp(-z/2);

    % L_n^{(alpha)}(z)
    if n == 0
        Ln = 1; c = c0;
    elseif n == 1
        Ln = -z + (alpha + 1); c = c1;
    else % n==2
        Ln = 0.5*( z.^2 - 2*(alpha+2)*z + (alpha+1)*(alpha+2) ); c = c2;
    end

    % L_{n-1}^{(alpha+1)}(z)
    if n == 0
        Lnm1 = 0; % convention
    elseif n == 1
        Lnm1 = 1; % L_0^{(alpha+1)}(z)
    else % n==2
        % L_1^{(alpha+1)}(z) = -z + (alpha+2)
        Lnm1 = -z + (alpha + 2);
    end

    dpsi = c .* env .* ( (alpha./(2*z) - 1/2).*Ln - Lnm1 );
    dpsi(z==0) = 0;
end
