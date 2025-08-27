% 辅助函数：计算局部Hessian和梯度
function [H_i, g_i, C_i, D_i] = computeLocalHessianAndGradient(T,Y_i, mu_i, i, N, nZa, nX_tilde_i, nZb, ...
 timeIdx_i,  x_init, nX, u_cl, f_model, Ts, x_meas, y_meas, h_model, V, P_init, rho,y_measurements_data)
   
import casadi.*;
    
    % Ti=T(i);
    % 获取Y_i的实际维度
    actual_dim = length(Y_i);
    
    % 创建与Y_i维度一致的符号变量
    Xi = SX.sym(['X_' num2str(i)], actual_dim, 1);
    
    % 根据实际维度重新计算nX_tilde_i
    nX_tilde_i_actual = actual_dim - nZa - nZb;
    
    % 使用更新后的nX_tilde_i继续计算
    % 构建子问题的目标函数
    OBJ_i = localObj_i(T,Xi, i, N, x_init, P_init, timeIdx_i, x_meas, y_meas, h_model, V,y_measurements_data);
    
    % 构建子问题的动力学约束
    U_segment = u_cl(timeIdx_i(1):(timeIdx_i(2)), :);
    xTilde_i = Xi(nZa+1:nZa+nX_tilde_i_actual);
    Fi = localDyn_i(Xi, i, N, nZa, nX_tilde_i_actual, nZb, timeIdx_i, T, x_init, nX, U_segment, f_model, Ts, xTilde_i);
   
    % 构造一个 CasADi Function 来计算 F_i(X_i)
F_func = Function(['F_func_' num2str(i)], {Xi}, {Fi});

% 在当前解 Y_i 上求值，得到数值形式的约束残差 D_i
D_i = full(F_func(Y_i));

    % 计算目标函数的梯度
    g_obj = gradient(OBJ_i, Xi);
    
    % 计算约束的雅可比矩阵（敏感性矩阵）
    J_Fi = jacobian(Fi, Xi);
    
    % 创建函数对象
    g_func = Function(['g_' num2str(i)], {Xi}, {g_obj});
    J_func = Function(['J_' num2str(i)], {Xi}, {J_Fi});
    
    % 求值
    g_i = full(g_func(Y_i));
    C_i = full(J_func(Y_i));
    
    % 计算Lagrangian的Hessian: H_i = ∇²J_i(X_i^+) + μ_i^T∇²F_i(X_i^+) + ρI
    % 首先计算目标函数的Hessian
    H_obj = hessian(OBJ_i, Xi);
    H_obj_func = Function(['H_obj_' num2str(i)], {Xi}, {H_obj});
    H_obj_val = full(H_obj_func(Y_i));
    
    
    
    m_constr = length(Fi);  % 约束维度
    H_constr_val = zeros(actual_dim, actual_dim);
    
    for k = 1:m_constr
        % 取约束 Fi(k)
        Fk = Fi(k);
        % 计算 Fi(k) 的 Hessian
        H_Fk_sx = hessian(Fk, Xi);
        H_Fk_func = Function(['H_Fk_func_' num2str(i) '_' num2str(k)], {Xi}, {H_Fk_sx});
        % 在 Y_i 上求值
        H_Fk_val = full(H_Fk_func(Y_i));
        % 累加 mu_i(k)*H_Fk_val
        H_constr_val = H_constr_val + mu_i(k) * H_Fk_val;
    end
    
    % 合并: Hessian = H_obj_val + H_constr_val + rho * I
    H_i = H_obj_val + H_constr_val;
    

    % 对Hessian进行特征值正则化处理（防止负曲率或过小特征值问题）
    % 调用之前定义的 regularizeH_reformulation 函数对H_i进行特征值修改
    H_i = regularizeH_reformulation(H_i);
end