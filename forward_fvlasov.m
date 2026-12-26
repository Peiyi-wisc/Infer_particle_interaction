function [f_hist] = forward_fvlasov(x, wx, W, ... %w_fun,
fin, t_seq)
% Forward continuous Vlasov solver
% Inputs:
% Outputs:
%   - f_hist: Nx*Nt, distribution matrix

shiftL = @(v) [v(end); v(1:end-1)];
shiftR = @(v) [v(2:end); v(1)];

%R = x - x.';         % Nx-by-Nx matrix of distances r = x_i - x_j
%W = w_fun(R);        % w(x_i-x_j) 

[Nx, ~] = size(x); dx = x(2)-x(1);
[Nt,~] = size(t_seq); dt = t_seq(2)-t_seq(1);
f_hist = zeros(Nx, Nt);
f_hist(:,1) = fin;

for n = 1:Nt-1
    fn = f_hist(:, n); % Nx*1    
       
    u = W * (fn .* wx); % w * f , Nx*1

    % Upwind flux divergence
    flux = max(u, 0) .* fn + min(u, 0) .* shiftR(fn);

    % divergence: (F_{i+1/2} - F_{i-1/2}) / dx
    flux_div = (flux - shiftL(flux)) / dx;

    % Explicit Euler
    fn1 = fn - dt * flux_div;
    f_hist(:, n+1) = fn1;
end

end