function [M_i_val, N_i_val] = computeMiNi(xTilde_i,s_minus, zeta_minus,...
        couplingDim, T, Y_all, i, N, ...
          nZa, nX_tilde_i, nZb, timeIdx_i, ...
          x_init, nX, f_model, Ts, ...
          x_meas, y_meas, h_model, V, P_init, rho, ...
          y_measurements_data,A_i,U_segment)
   
    
    import casadi.*;
    
    %% 定义 s_i 和 xi_i 的符号变量

    
    % 定义符号变量 s_i = [X_i; mu_i]
    nXi = length(Y_all{i});

    X_i = SX.sym(['X_i_' num2str(i)], nXi, 1);


    Fi = localDyn_i(X_i, i, N, nZa, nX_tilde_i, nZb, timeIdx_i, T, x_init, nX, U_segment, f_model, Ts, xTilde_i);
    
    constraint_dim = length(Fi);

    s_i = SX.sym(['s_i_' num2str(i)], nXi +constraint_dim, 1);
    
    % 把 s_i 拆分回 X_i, mu_i
    X_i = s_i(1 : nXi);
    mu_i = s_i(nXi+1 : end);
    
    % 定义符号变量 zeta_i = [Y_i; lambda]
    zeta_i = SX.sym(['zeta_i_' num2str(i)], nXi + couplingDim, 1);
    
    % 拆分成 Y_i, lambda 
    Y_i    = zeta_i(1 : nXi);
    lambda = zeta_i(nXi+1 : end);
    
    %% 构造增广拉格朗日的 KKT 残差 phi_i(s_i, zate_i) 
    
    % 目标函数1,2,3,4
    OBJ_i = localObj_i(T,X_i, i, N, x_init, P_init, timeIdx_i, x_meas, y_meas, h_model, V,y_measurements_data);
                      
    coupling_term = lambda.' * (A_i * X_i);
    
    regularization_term = 0.5 * rho * (X_i - Y_i)'*(X_i - Y_i);
   
    % Fi = localDyn_i(X_i, i, N, nZa, nX_tilde_i, nZb, timeIdx_i, T, x_init, nX, U_segment, f_model, Ts, xTilde_i);

    dynamic_term = mu_i'*Fi;
    
    % 完整目标函数
    f = OBJ_i + coupling_term + regularization_term + dynamic_term;

    grad_L_i = gradient(OBJ_i, X_i) + gradient(coupling_term, X_i) + gradient(regularization_term, X_i) + gradient(dynamic_term, X_i);
    % 定义 KKT 残差:
    % grad_L_i = gradient(f, X_i);
    
    phi_i = [ grad_L_i;
                Fi   ];
    
    %% 分别对 s_i 和 zate_i 做雅可比，得到 M_i, N_i 的符号形式 
    M_i = jacobian(phi_i, s_i);   % =>  d(phi_i)/d(s_i)
    N_i = jacobian(phi_i, zeta_i);  % =>  d(phi_i)/d(zate_i)
    
    %% 构造 CasADi Function 并在数值点上求值 
    M_i_fun = Function(['M_i_fun_' num2str(i)], {s_i,zeta_i}, {M_i});
    N_i_fun = Function(['N_i_fun_' num2str(i)], {s_i,zeta_i}, {N_i});
    
    % 数值求解
    M_i_val = full( M_i_fun(s_minus,zeta_minus) );
    N_i_val = full( N_i_fun(s_minus,zeta_minus) );
    
end
