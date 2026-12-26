function g_hist = adjoint_fvlasov(x, wx, W, f_hist, t_seq, gT)

Nx = length(x);     dx = x(2)-x(1);
Nt = length(t_seq); dt = t_seq(2)-t_seq(1);

g_hist = zeros(Nx,Nt);
g_hist(:,end) = gT;

for n = Nt:-1:2
    fn = f_hist(:,n); gn = g_hist(:,n);

    % Velocity field: w*f, Nx*1
    u = W*(wx.*fn);

    dg = gradient(gn,dx); % Central difference for the nonlocal term
    nonlocal = W*(wx.*fn.*dg); % Nonlocal term: w*(f*dg/dx)

    % Upwind derivatives for backward time evolution
    dg_forward = [diff(gn)/dx; (gn(end)-gn(end-1))/dx];
    dg_backward = [(gn(2)-gn(1))/dx; diff(gn)/dx];

    dg_upwind = dg_backward;
    dg_upwind(u>=0) = dg_forward(u>=0);

    RHS = nonlocal-u.*dg_upwind;

    % Backward time update
    g_hist(:,n-1) = gn-dt*RHS;
end
end