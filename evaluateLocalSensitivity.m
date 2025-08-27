function [b_i, B_i, C_i,h_i,D_i] = evaluateLocalSensitivity( ...
    T,Xi_plus, i, N, timeIndices, x_init, u_cl, f_model, Ts, ...
    x_meas, y_meas, h_model, V, P_init,L,y_measurements_data )
% evaluateLocalSensitivity：计算局部灵敏度 (ALADIN算法第2步)
% -------------------------------------------------------------------------
% 根据算法第2步 (见图片中的 eqn(14)):
%   b_i = H_i(X_i^+),
%   B_i = -∇H_i(X_i^+)^T,
%   C_i = ∇F_i(X_i^+).
%
% 输入:
%   Xi_plus    : 当前子问题的最优解
%   i          : 子窗口索引 (1..N)
%   N          : 子窗口数量
%   timeIndices: 每个子窗口的测量/时间分段索引, e.g. [k_start, k_end]
%   x_init     : 初始状态(仅在 i=1 时用于先验)
%   u_cl       : 全局控制输入序列
%   f_model    : 动力学模型
%   Ts         : 采样时间
%   x_meas,y_meas: 测量数据 (笛卡尔坐标)
%   h_model    : 测量模型
%   V          : 测量噪声加权矩阵
%   P_init     : 先验加权矩阵(仅 i=1 用到)
%
% 输出:
%   b_i        : H_i(X_i^+)
%   B_i        : -∇H_i(X_i^+)^T
%   C_i        : ∇F_i(X_i^+)
% -------------------------------------------------------------------------

    import casadi.*;

    % 1) 子窗口维度
    k_start = timeIndices(i,1);
    k_end   = timeIndices(i,2);
    Ti      = T(i);     % 当前子窗口时长(步数)
    nZa     = 3;  % 初始边界状态维度
    nZb     = 3;  % 末端边界状态维度
    nX      = 3;  % 每时刻状态维度
    nX_tilde_i = (Ti - 1)*nX;  
    nXi       = nZa + nX_tilde_i + nZb;

    % 2) 符号变量 Xi_sym
    Xi_sym = SX.sym(['X_' num2str(i)], nXi, 1);

    % 3) 构造残差函数 H_i(X)
    %    3.1 先验项(仅 i=1)
    zA = Xi_sym(1:nZa);
    zB = Xi_sym(end-nZb+1:end);
    h_residuals = SX.zeros(0,1);

  
    % 先验部分
if i == 1
   P_sqrt_inv = sqrtm(inv(P_init));  % 3×3
   prior_res = P_sqrt_inv * (zA - x_init);  % 3×1
  
   h_residuals = [h_residuals;prior_res];


end

%    3.2 测量残差
    V_sqrt_inv = sqrtm(inv(V));
    for k = 1 : Ti
        % 计算 x_k
        if k==1
            x_k = zA;    % 首端
        % elseif k==Ti
        %     x_k = zB;    % 末端
        else
            % 中间
            idx_local = nZa + (k-2)*nX + 1;
            x_k = Xi_sym(idx_local : idx_local + nX -1);
        end

        % 真实测量
        t_idx   = k_start + (k-1);  % 使 k=1 => t_idx=k_start
        y_actual = [y_measurements_data(t_idx,1); y_measurements_data(t_idx,2)];
        % 预测测量
        y_pred   = h_model(x_k(1), x_k(2), x_k(3));

        % 残差
        meas_res = V_sqrt_inv*( y_pred - y_actual);

        h_residuals = [h_residuals; meas_res];

    end 

    if i==N
       X_k=zB;
       T_idx   = k_end;
       y_actual = [y_measurements_data(T_idx,1); y_measurements_data(T_idx,2)];
        % 预测测量
        y_pred   = h_model(X_k(1), X_k(2), X_k(3));

        % 残差
        meas_res = V_sqrt_inv*( y_pred - y_actual);

        h_residuals = [h_residuals; meas_res];
    end
   h_i = h_residuals;

    % 4) 动力学约束 F_i(X)
    U_segment = u_cl(k_start:k_end, :);  % 当前子窗口控制
    xTilde_i_sym = Xi_sym(nZa+1 : nZa + nX_tilde_i);
    F_i = localDyn_i(Xi_sym, i, N, nZa, nX_tilde_i, nZb, ...
                     timeIndices(i,:), T, x_init, ...
                     nX, U_segment, f_model, Ts, xTilde_i_sym);
    F_func = Function(['F_func_' num2str(i)], {Xi_sym}, {F_i});


    % 5) 评估 b_i, B_i, C_i
    % b_i = H_i(X_i^+)
    h_i_func = Function(['h_i_' num2str(i)], {Xi_sym}, {h_i});
    b_i = full(h_i_func(Xi_plus));
    D_i = full(F_func(Xi_plus));

    % B_i = ∇H_i(X_i^+)^T
    J_h_i = jacobian(h_i, Xi_sym);
    J_h_i_func = Function(['J_h_i_' num2str(i)], {Xi_sym}, {J_h_i});
    B_i = full(J_h_i_func(Xi_plus))';

    % C_i = ∇F_i(X_i^+)
    J_F_i = jacobian(F_i, Xi_sym);
    J_F_i_func = Function(['J_F_i_' num2str(i)], {Xi_sym}, {J_F_i});
    C_i = full(J_F_i_func(Xi_plus));


   