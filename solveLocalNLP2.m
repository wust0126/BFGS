
function [x_plus,mu_plus,t1] = solveLocalNLP2(T,i, iter, lambda, rho, Y_all, A_i, N, x_init, P_init, timeIdx_i, x_meas, y_meas, h_model, V, nZa, nX_tilde_i, nZb, Ti, nX, U_segment, f_model, Ts,y_measurements_data)
    % solveLocalNLP：求解基于ALADIN方法的局部NLP子问题
    % 
    % 输入参数：
    % i: 当前子问题的编号
    % lambda: 拉格朗日乘子
    % rho: 正则化参数
    % Y_i: 一致点（当前迭代点）
    % A_i: 耦合矩阵
    % N: 总子问题数量
    % x_init: 初始状态
    % P_init: 初始先验加权矩阵
    % timeIdx_i: 当前子问题的时间索引
    % x_meas: 位置测量数据
    % y_meas: 其他测量数据
    % h_model: 测量模型
    % V: 测量噪声加权矩阵
    % nZa: 每个子窗口初始状态的维度
    % nX_tilde_i: 子窗口内部状态数量
    % nZb: 每个子窗口末端状态的维度
    % Ti: 当前子窗口时长
    % nX: 每个时刻的状态维度
    % U_segment: 当前子窗口的控制输入
    % f_model: 系统动力学模型
    % Ts: 采样时间
    %
    % 输出参数：
    % X_plus: 当前子问题的最优解
    
    import casadi.*;

     % --- 调试输出: 标识函数入口
    fprintf('\n=== 调试: 进入 solveLocalNLP, iter=%d, 子问题 i=%d ===\n', iter, i);

    % 创建优化变量
    Xi = SX.sym(['X_' num2str(i)], length(Y_all{i}), 1);
    
    % 获取子窗口内部状态（用于动力学约束）
    xTilde_i = Xi(nZa+1 : nZa+nX_tilde_i);
    
     % 调试输出: 决策变量初值
    % x0 = Y_all{i};
    
    % 1. 使用现有函数计算局部目标函数 J_i(X_i)
    OBJ_i = localObj_i(T,Xi, i, N, x_init, P_init, timeIdx_i, x_meas, y_meas, h_model, V,y_measurements_data);
    
    
    % 2. 添加耦合项和正则化项，构建完整目标函数
    coupling_term = lambda' * (A_i * Xi);
    
    regularization_term = 0.5 * rho * (Xi - Y_all{i})'*(Xi - Y_all{i});
    
    
    % 完整目标函数
    f = OBJ_i + coupling_term + regularization_term;
    
    % 3. 使用现有函数构建动力学约束 F_i(X_i) = 0
    Fi = localDyn_i(Xi, i, N, nZa, nX_tilde_i, nZb, timeIdx_i, T, x_init, nX, U_segment, f_model, Ts, xTilde_i);
    
    % 4. 设置NLP求解器
    nlp = struct('x', Xi, 'f', f, 'g', Fi);
    opts = struct();
    opts.ipopt.print_level = 5; % 增加打印级别，帮助调试
    % opts.ipopt.tol = 1e-2;      % 设置容忍度
    % opts.ipopt.max_iter = 1000;  % 最大迭代次数
    
    % 5. 创建求解器
    solver = nlpsol(['solver_' num2str(i)], 'ipopt', nlp, opts);
    
    % 6. 设置求解器初值
    x0 = Y_all{i};

   % fprintf('  初值 x0 (前10项) = %s ...\n', mat2str(x0(1:min(10,end)),4));

    % 7. 约束的上下界 (F_i(X_i) = 0)
    lbg = zeros(size(Fi));
    ubg = zeros(size(Fi));

     % 给决策变量 Xi 加上下界 ======
    lbx = -inf * ones(size(x0));
    ubx =  inf * ones(size(x0));
    % 假设 3 个一组 (x, y, theta)
    for k = 1:3:length(x0)
        lbx(k)   = -3;  ubx(k)   =  3;   % x
        lbx(k+1) = -3;  ubx(k+1) =  3;   % y
        lbx(k+2) = -pi; ubx(k+2)=  pi; % theta
    end

    % 8. 求解NLP问题
    tic;
    sol = solver('x0', x0, 'lbg', lbg, 'ubg', ubg,'lbx',lbx,'ubx',ubx);
    t1=toc;
    
    % 9. 获取求解结果
    x_plus = full(sol.x);
   mu_plus = full(sol.lam_g);
end
