function output = distributedSQP(input)
% distributedSQP 分布式顺序二次规划（SQP）求解器
%   输入：
%       input 是一个结构体，包含以下字段：
%           couplingDim   - 全局耦合约束的维数
%           N             - 子问题个数
%           T             - 各子窗口时长向量
%           timeIndices   - [N,2]矩阵，每行存储子窗口的起始和结束测量时刻
%           nZa           - 决策变量中 z^a 部分的维数
%           nX            - 内部状态维数
%           nZb           - 决策变量中 z^b 部分的维数
%           x_meas, y_meas- 测量数据向量
%           u_cl          - 控制输入序列（矩阵）
%           localDyn_i    - 函数句柄，用于计算局部动态约束，形式如：
%                           Fi = localDyn_i(Xi, i, N, nZa, (T(i)-1)*nX, nZb, timeIndices(i,:), T(i), x_init, nX, U_segment, f_model, Ts, xTilde_i)
%           x_init        - 初始状态
%           f_model       - 动力学模型函数
%           Ts            - 采样时间
%           h_model       - 测量模型函数
%           V             - 测量噪声或加权矩阵
%           P_init        - 初始协方差或权重矩阵
%           A_i           - 单元数组，每个元素为对应子问题的矩阵 A_i
%           offsetIndex   - 向量，记录各子问题解在全局决策变量 Xall 中的起始索引
%           Xall          - 全局决策变量
%           x_opt         - 参考Split MHE的全局最优解
%           Y_all         - 初始化每个子窗口的解 Y_all{i}   
%
%   输出：
%       output 是一个结构体，包含以下字段：
%           X_opt             - 最终拼接的全局解
%           SQP_time          - SQP 算法运行时间
%           delta_norm_history- 每次迭代中各子问题 ΔX_i 的范数（矩阵的每行对应一次迭代）
%           x_temp            - 每次迭代中全局解与参考解 x_opt 的无穷范数差值历史
%           total_time        - 算法整体运行时间

    %% 提取输入结构体中的变量
    couplingDim = input.couplingDim;
    N           = input.N;
    T           = input.T;
    timeIndices = input.timeIndices;
    nZa         = input.nZa;
    nX          = input.nX;
    nZb         = input.nZb;
    x_meas      = input.x_meas;
    y_meas      = input.y_meas;
    u_cl        = input.u_cl;
    localDyn_i  = input.localDyn_i;
    x_init      = input.x_init;
    f_model     = input.f_model;
    Ts          = input.Ts;
    h_model     = input.h_model;
    V           = input.V;
    P_init      = input.P_init;
    A_i         = input.A_i;
    offsetIndex = input.offsetIndex;
    Xall        = input.Xall;
    x_opt       = input.x_opt;
    Y_all       = input.Y_all; 
   y_measurements_data =input.y_measurements_data;
    % 正则化参数（可根据需要调整）
    rho = 1e+3;
    
    %% 初始化全局对偶变量与各子问题变量
    lambda = zeros(couplingDim, 1);
    mu_all = cell(N, 1);
    
    % 初始化每个子窗口的局部对偶变量 mu_all{i}
    for i = 1:N
        Ti = T(i);
        U_segment = u_cl(timeIndices(i,1):(timeIndices(i,2)), :);
        nXi = nZa + (Ti - 1) * nX + nZb;
        Xi_temp = zeros(nXi, 1);
        xTilde_i_temp = Xi_temp(nZa+1:nZa+(Ti-1)*nX);
        Fi_temp = localDyn_i(Xi_temp, i, N, nZa, (Ti-1)*nX, nZb, timeIndices(i,:), T, x_init, nX, U_segment, f_model, Ts, xTilde_i_temp);
        constraint_dim = length(Fi_temp);
        mu_all{i} = zeros(constraint_dim, 1) + rand(constraint_dim, 1);
    end
    
    % 预分配存储矩阵（用于存储算法中的中间变量）
G_all = cell(N, 1);  % 存储每个子问题的G_i
Q_all = cell(N, 1);  % 存储每个子问题的Q_i
R_all = cell(N, 1);  % 存储每个子问题的R_i
H_all = cell(N, 1);  % 存储每个子问题的H_i（Hessian矩阵）
g_all = cell(N, 1);  % 存储每个子问题的g_i（梯度）
C_all = cell(N, 1);  % 存储每个子问题的C_i（敏感性矩阵）
D_all = cell(N, 1);   % 用于存储每个子问题的约束残差 D_i   


    delta_norm_history = [];
    x_temp3 = [];
    
    prev_delta_norm = ones(1, N);
    current_delta_norm = ones(1, N);
    
    % 设置外部迭代次数
    num_iterations = 50;
    
    % 存储各子问题的增量与更新解
    delta_X_i = cell(N, 1);
    Y_new = cell(N, 1);
    
    %% 主循环：分布式 SQP 迭代

    T1=0;
    T2=0;

  T3=0;
    for iter = 1:num_iterations
        % 步骤1：局部更新梯度、Hessian 及敏感性矩阵
        
        for i = 1:N
            
            mu_i = mu_all{i};
            % 调用用户自定义函数 computeLocalHessianAndGradient
            [H_i, g_i, C_i,D_i] = computeLocalHessianAndGradient(T,Y_all{i}, mu_i, i, N, nZa, (T(i)-1)*nX, nZb, ...
                timeIndices(i,:), x_init, nX, u_cl, f_model, Ts, x_meas, y_meas, h_model, V, P_init, rho,y_measurements_data);
            
            H_all{i} = H_i;
            g_all{i} = g_i;
            C_all{i} = C_i;
            D_all{i} = D_i;

            H_inv = inv(H_i);
            
            G_all{i} = A_i{i} * H_inv * A_i{i}';
            Q_all{i} = A_i{i} * H_inv * C_i';
            R_all{i} = C_i * H_inv * C_i';
        end
        
        
        % 步骤2：更新全局对偶变量 lambda
       
        q = zeros(couplingDim, 1);
        for i = 1:N
            q = q + (Q_all{i} * (inv(R_all{i})*C_all{i}) - A_i{i}) * inv(H_all{i})*g_all{i}-Q_all{i} *inv(R_all{i})*D_all{i};
        end
        p = zeros(couplingDim, 1);
        for i = 1:N
            p = p + A_i{i} * Y_all{i};
        end
        p = p + q;
        
        G_sum = zeros(couplingDim, couplingDim);
        for i = 1:N
            G_sum = G_sum + G_all{i} - Q_all{i}*(R_all{i}\Q_all{i}');
        end
        
        tic;
        lambda = G_sum \ p;
        t1=toc;
        T1=T1+t1;

        % 步骤3：局部更新 μ_i 和决策变量增量 ΔX_i
        new_delta_norm = zeros(1, N);
        t2 =[];
        for i = 1:N
            t2_start = tic;
            mu_all{i} = -R_all{i}\(C_all{i} * (H_all{i}\g_all{i}) + Q_all{i}' * lambda-D_all{i});
            delta_X_i{i} = -H_all{i}\(g_all{i} + C_all{i}' * mu_all{i} + A_i{i}' * lambda);
            
            t2=[t2,toc];
            
            Y_new{i} = Y_all{i} + delta_X_i{i};
            Y_all{i} = Y_new{i};
            
            new_delta_norm(i) = norm(delta_X_i{i});
            
        end
        t2_max=max(t2);
        T2=T2+t2_max;
        
% T3=T1+T2
        % 组装全局解 X_opt（拼接各子问题的解）
        X_opt = zeros(length(Xall), 1);
        for i = 1:N
            Ti = T(i);
            nX_tilde_i = (Ti - 1) * nX;
            nXi = nZa + nX_tilde_i + nZb;
            X_opt(offsetIndex(i):offsetIndex(i)+nXi-1) = Y_all{i};
        end
        
        % 记录全局解与参考解 x_opt 的无穷范数差值
        x_temp3 = [x_temp3, norm(X_opt - x_opt, inf)];
        
        % 可选：绘制收敛曲线
        figure(3)
        semilogy(x_temp3, 'LineWidth', 2)
        xlabel('Iteration')
        ylabel('||X_{opt} - x_{opt}||_\infty')
        title('Global Solution Convergence')
        grid on;
        
        % % 记录每次迭代中各子问题 ΔX_i 的范数
        % delta_norm_history = [delta_norm_history; new_delta_norm];
        % 
        % prev_delta_norm = current_delta_norm;
        % current_delta_norm = new_delta_norm;
    end
    distributedSQP_method_time = T1+T2;
    
 
    % % 计算 SQP 时间（采用最新一次局部更新时间叠加）
    % SQP_time = T1_elapsed + max(T2);
    
    %% 将结果封装到输出结构体 output 中
    output = struct();
    output.Y_all = Y_all;
    output.X_opt = X_opt;
    output.distributedSQP_method_time = distributedSQP_method_time;
    % output.delta_norm_history = delta_norm_history;
    output.x_temp3 = x_temp3;
    % output.total_time = total_time;
end
