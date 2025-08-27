clear all 
close all
clc
format long
% 引入 CasADi 库
    import casadi.*;

    % 加载保存的数据
    data = load('simulated_data.mat'); % 加载数据文件
    data1 = load('data1.mat'); % 加载数据文件
    data2 = load('data2.mat'); % 加载数据文件
    data3 = load('data3.mat'); % 加载数据文件
    data4 = load('data4.mat'); % 加载数据文件
    u_cl = data.u_cl; % 提取控制输入
    y_measurements_data = data.y_measurements; % 提取测量数据（无噪声）
    y_noise_data = data.y_noise; % 提取测量数据（有噪声）
    X_sol = data1.X_sol; % 提取MHE的解；
    x_opt = data2.x_opt;
    X_split = data2.X_split; % 提取Split MHE的解；
    x_split = data3.x_split; % 提取sqp的解；
    x_sqp = data4.X_opt;
    x_g = data3.X_opt;
    x_temp3 = data4.x_temp3;
    x_temp2 = data3.x_temp2;

    % 转换极坐标：笛卡尔坐标 (x_meas, y_meas)
    x_meas = y_measurements_data(:,1).*cos( y_measurements_data(:,2) );
    y_meas = y_measurements_data(:,1).*sin( y_measurements_data(:,2) );
    alpha  = y_measurements_data(:,2);

    % 设置时间窗口的参数和系统参数
    L = 25; % 估计的时间窗口长度
    N = 4;  % 将整个时间窗口分成 N=4 个子窗口

    % 计算前N-1个子窗口的长度 t，以及最后一个的 tN
    t   = floor(L/N);  
    tN  = L - (N-1)*t; % 补足剩余

    T = zeros(1,N);  % 大小 N
    for i=1:(N-1)
        T(i) = t;    % 前 N-1 段都设成 t
    end
        T(N) = tN;   % 最后一段

    Ts = 0.2;        % 采样时间(欧拉步长)
   
    % 系统维度
    nZa = 3;        % 子窗口 i 的初始边界状态 z_i^a 的维度
    nZb = 3;        % 子窗口 i 的末端边界状态 z_i^b 的维度
    nX  = 3;        % 系统状态向量 x 的维度 (例如，x 、y 和θ的坐标)
   
    n_states   = 3; % (x, y, theta)
    n_controls = 2; % (v, omega)

    % 先验初始状态, 与集中式相同
    x_init = [0.1; 0.1; 0.0];

    % 初始状态权重矩阵 P_init, 与集中式相同
    P_init = diag([1,1,0.1]);

    % 测量噪声加权 V, 与集中式相同
    V = diag([0.1, deg2rad(2)]);

    % 定义动力学 (同集中式, v*cos(theta), v*sin(theta), omega )
    x_sym     = SX.sym('x'); 
    y_sym     = SX.sym('y'); 
    th_sym    = SX.sym('theta');
    v_sym     = SX.sym('v');
    omega_sym = SX.sym('omega');
    rhs = [ v_sym*cos(th_sym);
            v_sym*sin(th_sym);
            omega_sym ];
    f_model = Function('f_model',{x_sym,y_sym,th_sym,v_sym,omega_sym}, {rhs});
    
    % 定义测量模型, 同集中式
    % [ r ] = [ sqrt(x^2+y^2) ]
    % [alpha]   [ atan2(y, x) ]
    r_sym  = SX.sym('r');
    a_sym  = SX.sym('alpha');
    meas_rhs = [ sqrt(x_sym^2 + y_sym^2);
                 atan2(y_sym, x_sym)];
    h_model  = Function('h_model',{x_sym,y_sym,th_sym},{meas_rhs});

    % 初始化目标函数和约束
    OBJ = 0;         % 全局目标函数，累加所有子窗口的目标函数
    G   = {};        % 全局约束列表，包含所有子窗口的动力学约束和耦合约束
    Xall = SX([]);   % 全局决策变量向量，包含所有子窗口的决策变量
    
    % 初始化每个子窗口在全局决策变量向量中的起始索引
    offsetIndex = zeros(N,1);  % offsetIndex(i) 表示第 i 个子窗口 X_i 在 Xall 中的起始位置
    %  根据 T(i) 决定每个子窗口覆盖的测量时刻区间
    timeIndices = zeros(N,2); 
  
    % 令第 1 个子窗口从测量时刻 1 开始
    k_start = 1;
    for k = 1:N-1
        k_end = k_start + t - 1;  % 含首尾
        timeIndices(k,:) = [k_start, k_end]; % 表示第 k 子窗口覆盖的测量时刻区间
        k_start = k_end + 1;
    end
    % 最后一段
    k_end = k_start + tN ; 
    timeIndices(N,:) = [k_start, k_end];
    
    % 构建子窗口的决策变量、目标函数和动力学约束 
    idxU=1;  % 用于在u_cl中按段索引
    for i = 1:N
        Ti = T(i); % 子窗口时长
        timeIdx_i = timeIndices(i,:);  % 第 i 段的测量区间
         
        % 计算子窗口内部状态的总维度
        nX_tilde_i = (Ti - 1) * nX;    % 子窗口内部有 (Ti -1) 个状态，每个状态维度为 nX

        % 计算每个子窗口的总决策变量维度
        nXi = nZa + nX_tilde_i + nZb;  % 每个子窗口的决策变量 X_i = [z_i^a; x_tilde_i; z_i^b]
   
        % 定义第 i 个子窗口的符号决策变量 X_i
        % X_i 包含 [z_i^a; x_tilde_i; z_i^b]
        Xi = SX.sym(['X_' num2str(i)], nXi, 1);   % 创建符号变量 X_i，维度为 nXi x 1
        
        % 记录 X_i 在全局决策变量 Xall 中的起始位置
        offsetIndex(i) = length(Xall) + 1;
        
        % 将 X_i 拼接到全局决策变量向量 Xall 中
        Xall = [Xall; Xi];   

        Xi = Xall(offsetIndex(i):offsetIndex(i) + nXi - 1);
        xTilde_i = Xi(nZa+1:nZa+nX_tilde_i);
        % 
        % % 构建第 i 个子窗口的目标函数 J_i(X_i) 
        % % 调用自定义函数 localObj_i 计算子窗口的目标函数
         OBJ_i = localObj_i(T,Xi, i, N, x_init, P_init, timeIdx_i, x_meas, y_meas, h_model, V,y_measurements_data);
        % % 将子窗口的目标函数累加到全局目标函数 OBJ 中
         OBJ  = OBJ + OBJ_i;
        % 
        % % 构建第 i 个子窗口的动力学约束 F_i(X_i) = 0 
        % % 从u_cl中取出该子窗口对应的 (Ti-1) 个控制
         U_segment = u_cl( timeIndices(i,1):(timeIndices(i,2)), : ); 
        % 
        % % 调用自定义函数 localDyn_i 构建子窗口的动力学约束
         Fi = localDyn_i( Xi, i, N, nZa, nX_tilde_i, nZb, timeIdx_i, T, x_init, nX, U_segment, f_model, Ts,xTilde_i );
        % 
        % % 将动力学约束添加到全局约束列表 G 中
         G  = {G{:}, Fi};    
        % 
         idxU= idxU + (Ti-1);  % 往后移动 (Ti-1) 步, 用于下个子窗口
    end
    
    % 构建耦合约束 sum_i A_i * X_i = 0
    couplingDim = (N-1) * nZb;   % 总耦合约束的维度，每对相邻子窗口贡献 nZb 个等式
    A_couple = zeros(couplingDim, length(Xall)); % 构造一个数值矩阵
    rowOffset = 0;    % 当前耦合约束向量的填充位置偏移量，用来记录当前正在处理哪一行（对应哪对子窗口）的耦合方程。
    for i = 1:(N-1)
        Ti   = T(i);  % 子窗口时长
        Ti1  = T(i+1);
        
        % 获取第 i 个子窗口的末端状态 z_i^b
        idx_i = offsetIndex(i);      % 第 i 个子窗口 X_i 在 Xall 中的起始索引
        nX_tilde_i = (Ti - 1) * nX;  % 子窗口内部有 (Ti -1) 个状态，每个状态维度为 nX
        % z_i^b 位于 X_i 的最后 nZb 个元素
        Xi_b = Xall(idx_i + (nZa + nX_tilde_i) : ...
                    idx_i + (nZa + nX_tilde_i + nZb -1));
        colStart_b = idx_i + (nZa + nX_tilde_i);
        colEnd_b   = colStart_b + nZb -1;

        % 获取第 i+1 个子窗口的初始状态 z_{i+1}^a 
        idx_ip1 = offsetIndex(i+1);  % 第 i+1 个子窗口 X_{i+1} 在 Xall 中的起始索引
        % z_{i+1}^a 位于 X_{i+1} 的前 nZa 个元素
        Xip1_a = Xall(idx_ip1 : idx_ip1 + nZa -1);
        colStart_a = idx_ip1;
        colEnd_a =  colStart_a + nZa -1;

        % 当前这条耦合约束对应的行范围
        rowRange = rowOffset + (1:nZb);

        % 在 A_couple(rowRange, Xi_b) 处放置 +I_nZb
        A_couple(rowRange,colStart_b : colEnd_b) = eye(nZb);
    
        % 在 A_couple(rowRange, Xip1_a) 处放置 -I_nZb
        A_couple(rowRange, colStart_a : colEnd_a) = -eye(nZb);

        % 更新填充位置偏移量
        rowOffset = rowOffset + nZb;
    end
    
    couplingConstr = A_couple * Xall;  
  
    % % 将耦合约束添加到全局约束列表 G 中
     G   = {G{:}, couplingConstr};
    % 
    % % 将所有约束从单元格列表合并成一个全局约束向量
     G_all = vertcat(G{:});

% 提取 Ai
A_i = cell(N, 1);  % 存储每个子矩阵 A_i

colStart = 1;  % 每个 A_i 在 A_couple 中的起始列

for i = 1 : N
    % 计算当前 A_i 在 A_couple 中的结束列
    Ti = T(i);
    nX_tilde_i = (Ti - 1) * nX;  % 当前子窗口的状态维度
    nXi = nZa + nX_tilde_i + nZb;  % 计算当前子窗口的决策变量维度
    colEnd = colStart + nXi - 1;  % 当前 A_i 在 A_couple 中的结束列
    
    A_i{i} = A_couple(:, colStart:colEnd);  % 提取第 i 个 A_i
    colStart = colEnd + 1;  % 更新下一个 A_i 的起始列
    
end


 % 初始化每个子窗口的解 Y_all{i}
for i = 1:N
    Ti = T(i);  % 获取当前子窗口时长
    nX_tilde_i = (Ti - 1) * nX;  % 当前子窗口的内部状态数量
    nXi = nZa + nX_tilde_i + nZb;  % 当前子窗口的决策变量维度

    % 为每个子窗口的解 Yi 赋初值
    Y_all{i} = zeros(nXi, 1);  % 初始赋零值

    % 使用测量数据填充初始值（x_meas 和 y_meas）
    k_start = timeIndices(i, 1);
    k_end = timeIndices(i, 2);

    % z_i^a 对应测量时刻 k_start
    Y_all{i}(1) = x_meas(k_start);
    Y_all{i}(2) = y_meas(k_start);
    Y_all{i}(3) = 0;  % 这里假设theta = 0

    % 对于内部状态 (Ti-1 个时刻)
    for k = 1:(Ti - 1)
        idxVar = nZa + (k - 1) * nX;  
        measIdx = k_start + k;  % 对应的测量时刻
        Y_all{i}(idxVar + 1) = x_meas(measIdx);
        Y_all{i}(idxVar + 2) = y_meas(measIdx);
        Y_all{i}(idxVar + 3) = 0;  % 假设theta = 0
    end

    % z_i^b 对应测量时刻 k_end
    if i<N
    idxVarEnd = nZa + nX_tilde_i;
    Y_all{i}(idxVarEnd + 1) = x_meas(k_end+1);
    Y_all{i}(idxVarEnd + 2) = y_meas(k_end+1);
    Y_all{i}(idxVarEnd + 3) = 0;  % 假设theta = 0
    end

    if i==N
    idxVarEnd = nZa + nX_tilde_i;
    Y_all{i}(idxVarEnd + 1) = x_meas(k_end);
    Y_all{i}(idxVarEnd + 2) = y_meas(k_end);
    Y_all{i}(idxVarEnd + 3) = 0;  % 假设theta = 0
    end

end

%% 算法2：

% 初始化参数和变量
max_iter = 50;     % 最大迭代次数
rho = 1e+3;        % 正则化参数
tol = 1e-8;        % 收敛容差

% 初始化全局对偶变量λ
lambda = zeros(couplingDim, 1);  

mu_all = cell(N,1);
s_all  = cell(N,1);  % s_i = [X_i; mu_i]
X_all  = cell(N,1);  % 用于保存各子系统的 X_i

s = cell(N, 1);
zeta = cell(N, 1);

% 初始化局部对偶变量μ_i
for i = 1:N
    Ti = T(i);
    nX_tilde_i = (Ti - 1)*nX;
    nXi = nZa + nX_tilde_i + nZb;

    X_all{i} = Y_all{i};

    % 临时构造一个与F_i对应的矩阵Fi，得到约束维度
    Xi_temp = SX.zeros(nXi,1);
    xTilde_temp = Xi_temp(nZa+1 : nZa+nX_tilde_i);  % 提取x_tilde
    U_segment = u_cl(timeIndices(i,1):(timeIndices(i,2)), :);  % 获取控制输入
    
    % 计算动力学约束Fi
     Fi_temp = localDyn_i(Xi_temp, i, N, nZa, (Ti-1)*nX, ...
                nZb, timeIndices(i,:), T, x_init, ...
                nX, U_segment, f_model, Ts, xTilde_temp );
    
    % 获取约束维度
    constraint_dim = length(Fi_temp);
    mu_all{i} = zeros(constraint_dim,1)+rand(constraint_dim, 1);  % 初始化局部对偶变量mu_i
   
end

% 初始化存储变量,预分配存储中间变量的矩阵
G_all = cell(N, 1);   % 存储每个子问题的G_i
Q_all = cell(N, 1);   % 存储每个子问题的Q_i
R_all = cell(N, 1);   % 存储每个子问题的R_i
H_all = cell(N, 1);   % 存储每个子问题的H_i（Hessian矩阵）
g_all = cell(N, 1);   % 存储每个子问题的g_i（梯度）
C_all = cell(N, 1);   % 存储每个子问题的C_i（敏感性矩阵）
D_all = cell(N, 1);   % 用于存储每个子问题的约束残差 D_i 

M_all = cell(N,1);    % 存储M_i矩阵
N_all = cell(N, 1);   % 存储N_i矩阵

s_minus = cell(N, 1);
zeta_minus = cell(N, 1);
delta_X_i = cell(N, 1);

for i = 1:N
    X_i_init = X_all{i};
    mu_i_init = mu_all{i};
    s_minus{i} = [X_i_init; mu_i_init];
    zeta_minus{i} = [Y_all{i}; lambda];  % zeta_i = [Y_i^+; λ]
    
    % s{i} = [X_i_init; mu_i_init];
    % zeta{i} = [Y_all{i}; lambda]; 

end
T1=0;T2=0;T3=0;T4=0;
   t1 =[];
   iter=0;
  for i = 1:N
    
    % fprintf('\n--- 调试: 准备调用 solveLocalNLP, 子问题 i = %d, iter = %d ---\n', i, iter);

    timeIdx_i = timeIndices(i,:);  % 取出子窗口 i 的起止测量时刻
    U_segment = u_cl(timeIdx_i(1) : timeIdx_i(2), :);

    A_i_numeric = double(A_i{i});  % 如果A_i是cell数组
    Ti = T(i);
    nX_tilde_i = (Ti - 1) * nX;
    % nX_tilde = (Ti - 1) * nX;

    % t1_start = tic;

    [X_plus{i},mu_all{i},tt1] = solveLocalNLP2(T,i, iter, lambda, rho, Y_all, A_i_numeric, N, x_init, P_init, timeIdx_i, x_meas, y_meas, h_model, V, nZa, nX_tilde_i, nZb, Ti, nX, U_segment, f_model, Ts,y_measurements_data);

     t1=[t1,tt1];

  end
 t1_max=max(t1);
 T1=T1+t1_max

 zeta_minus{i} = [Y_all{i}; lambda];
   s_minus{i}  = [X_plus{i}; mu_all{i}];


% 实现算法2的主循环

x_temp1 = [];
% x_temp2 = [];
% x_temp3 = [];
for iter = 1:max_iter

        % 步骤1：评估梯度、Hessian和敏感性矩阵
       
        for i  = 1:N 
          X_i  = X_all{i};
          mu_i = mu_all{i};

            % 调用函数 computeLocalHessianAndGradient
            [H_i, g_i, C_i,D_i] = computeLocalHessianAndGradient(T,X_i, mu_i, i, N, nZa, (T(i)-1)*nX, nZb, ...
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
            p = p + A_i{i} * X_all{i};
        end
        p = p + q;
        
        G_sum = zeros(couplingDim, couplingDim);
        for i = 1:N
            G_sum = G_sum + G_all{i} - Q_all{i}*(R_all{i}\Q_all{i}');
        end

         tic;

        lambda = G_sum \ p;
        t2=toc;
        T2=T2+t2;

        % 步骤3：局部更新 μ_i 和决策变量增量 ΔX_i
        
        t3 =[];

    offset = 0;
    X_opt = [];

        for i = 1:N
            t3_start = tic;

            mu_all_hat{i} = -R_all{i}\(C_all{i} * (H_all{i}\g_all{i}) + Q_all{i}' * lambda-D_all{i});
            delta_X_i{i} = -H_all{i}\(g_all{i} + C_all{i}' * mu_all_hat{i} + A_i{i}' * lambda);
           
              t3=[t3,toc];

            Y_all{i} = X_all{i} + delta_X_i{i};
       
          
        X_opt = [X_opt; Y_all{i}];
        offset = offset + nXi;

        end
        t3_max=max(t3);
        T3=T3+t3_max;


         t4 =[];
    % 步骤4：使用敏感性辅助求解局部NLP
     for i = 1:N
         Ti = T(i);
         nX_tilde_i = (Ti - 1)*nX;
         nXi = nZa + nX_tilde_i + nZb;

        % 更新临时变量，确保每次迭代都使用最新的值
        xTilde_i = X_all{i}(nZa+1 : nZa+nX_tilde_i);  % 提取x_tilde
        timeIdx_i = timeIndices(i,:);
        U_segment = u_cl(timeIndices(i,1):(timeIndices(i,2)), :);  % 获取控制输入
        
        A_i_numeric = double(A_i{i});


         % 计算 M_i, N_i
         [M_i_val, N_i_val] = computeMiNi( xTilde_i,s_minus{i}, zeta_minus{i}, ...
                                        couplingDim, T, Y_all, i, N, ...
                                         nZa, nX_tilde_i, nZb, timeIdx_i, ...
                                         x_init, nX, f_model, Ts, ...
                                         x_meas, y_meas, h_model, V, P_init, rho, ...
                                          y_measurements_data,A_i_numeric,U_segment);
            M_all{i} = M_i_val;
            N_all{i} = N_i_val;

            M_all{i} = regularizeH_reformulation( M_all{i});
        
           M_inv = inv( M_all{i});

        zeta_i_new = [Y_all{i}; lambda];
        Delta_zeta_i = zeta_i_new - zeta_minus{i};

       t4_start = tic;
        
        % 应用敏感性公式，更新Y_all{i}

        s_i_plus  = s_minus{i}- M_inv * N_all{i}* Delta_zeta_i;
        
        t4=[t4,toc];

        % 提取 X_i_plus 和 mu_i_plus
        X_i_plus  = s_i_plus(1:nXi);
        mu_i_plus = s_i_plus(nXi+1:end);

       
          
         X_all{i}  = X_i_plus;
         mu_all{i} = mu_i_plus;

       
        
         zeta_minus{i} = [Y_all{i}; lambda];
         s_minus{i}  = [Y_all{i}; mu_all_hat{i}];


         % zeta{i} = [Y_all{i}; lambda];
         % s{i}    = [Y_all{i}; mu_all_hat{i}];
         
     end

     t4_max=max(t4)
     T4=T4+t4_max

    % 记录全局解与参考解 x_opt 的无穷范数差值
        x_temp1 = [x_temp1, norm(X_opt - x_opt, inf)];
        % x_temp3 = [x_temp3, norm(x_sqp - x_opt, inf)];
        % x_temp2 = [x_temp2, norm(x_g - x_opt, inf)];
        % 可选：绘制收敛曲线
        % figure(3)
        % semilogy(x_temp2, 'LineWidth', 2)
        % 
        % xlabel('k','FontName', 'Times New Roman', 'FontSize', 12)
        % ylabel('$\sum^N_{i=1}\|Y_{i}^{k} - Y_{i}^*\|_\infty$','Interpreter', 'latex','FontName', 'Times New Roman', 'FontSize', 12)
        % grid on;
        % hold on;
        % semilogy(x_temp1,'g', 'LineWidth', 2)
        % grid on;
        % hold on;
        % semilogy(x_temp3,'k--', 'LineWidth', 2)
        % legend('Efficient Gauss-Newton ALADIN','Efficient Sensitivity Assisted ALADIN','Efficient Distributed SQP','FontName', 'Times New Roman', 'FontSize', 12);
  
end
sensitivity_method_time = T1+T2+T3+T4


figure(3)
        semilogy(x_temp2, 'LineWidth', 2)

        xlabel('k','FontName', 'Times New Roman', 'FontSize', 12)
        ylabel('$\sum^N_{i=1}\|Y_{i}^{k} - Y_{i}^*\|_\infty$','Interpreter', 'latex','FontName', 'Times New Roman', 'FontSize', 12)
        grid on;
        hold on;
        semilogy(x_temp1,'g', 'LineWidth', 2)
        grid on;
        hold on;
        semilogy(x_temp3,'k--', 'LineWidth', 2)
        legend('Efficient Gauss-Newton ALADIN','Efficient Sensitivity Assisted ALADIN','Efficient Distributed SQP','FontName', 'Times New Roman', 'FontSize', 12);
  
        % 由于 MATLAB 的默认字体可能不是 Times New Roman，下面的代码中
% 使用 'FontName','Times New Roman' 来统一字体，并设定字体大小为 12。



save('data5.mat','x_temp1','sensitivity_method_time');
% 将解组装成原始状态格式
x_sensitivity = zeros(L+1, 3);  % L+1 个时刻, each row (x,y,theta)
rowpos = 1; % 当前行索引
for i=1:N
    Ti = T(i);  % 获取子窗口的时长
    nX_tilde_i = (Ti-1)*3;  % 子窗口内部状态数量
    nXi = 3 + nX_tilde_i + 3;  % 该子窗口的总状态数量

    off = offsetIndex(i); % 获取子窗口在X_opt中的起始索引
    Xi_opt = X_opt(off : off+nXi-1); % 提取子窗口的优化结果

    % z_i^a (窗口起始状态)
    zA = Xi_opt(1:3)';
    x_sensitivity (rowpos,:) = zA;
    rowpos = rowpos + 1;

    % 中间 (Ti-1) 个状态
    for kk=1:(Ti-1)
        idx_local = 3 + (kk-1)*3;
        xk = Xi_opt(idx_local+1 : idx_local+3)';
        x_sensitivity (rowpos,:) = xk;
        rowpos = rowpos + 1;
    end
    
    % z_i^b (窗口末尾状态)
    if i==N  % 最后一个子窗口
        zB = Xi_opt(end-2:end)';
        x_sensitivity (rowpos,:) = zB;
    else
        % 对于非最后子窗口，z_i^b 与后面窗口的 z_{i+1}^a 相同，避免重复
        rowpos = rowpos;
    end
end

 % 绘图
    tspan = (0:L)*Ts;

    figure; 
    subplot(311);
    plot(tspan,  y_noise_data(:,1).*cos(y_noise_data(:,2)), 'r','LineWidth',1.5); hold on;
    plot(tspan,X_sol(:,1),'g','linewidth',1.5); hold on
    plot(tspan,  X_split(:,1), 'b--','LineWidth',1.5);hold on
    plot(tspan,  x_split(:,1), 'K:','LineWidth',1.5);hold on
    plot(tspan,  x_sensitivity (:,1), 'c.','LineWidth',1.5);hold on
    axis([0 tspan(end) 0 1.8]); hold on % 设置 x-轴为时间，y-轴为 x 坐标的范围
    xlabel('time(s)'); ylabel('x(m)'); grid on; legend('Measurement','MHE','Split MHE','SQP','Sensitivity');

    subplot(312);
    plot(tspan,  y_noise_data(:,1).*sin(y_noise_data(:,2)), 'r','LineWidth',1.5); hold on;
    plot(tspan,X_sol(:,2),'g','linewidth',1.5); hold on
    plot(tspan,  X_split(:,2), 'b--','LineWidth',1.5);hold on
    plot(tspan,  x_split(:,2), 'K:','LineWidth',1.5);hold on
    plot(tspan,  x_sensitivity (:,2), 'c.','LineWidth',1.5);hold on
    axis([0 tspan(end) 0 1.8]); hold on % 设置 x-轴为时间，y-轴为 x 坐标的范围
    xlabel('time(s)'); ylabel('y(m)'); grid on; legend('Measurement','MHE','Split MHE','SQP','Sensitivity');

    subplot(313);
    plot(tspan,X_sol(:,3),'g','linewidth',1.5); hold on
    plot(tspan,  X_split(:,3), 'b--','LineWidth',1.5);hold on
    plot(tspan,  x_split(:,3), 'K:','LineWidth',1.5);hold on
    plot(tspan,  x_sensitivity (:,3), 'c.','LineWidth',1.5);hold on
    xlabel('time(s)'); ylabel('\theta(rad)'); grid on;
    axis([0 tspan(end) -pi/4 pi/2]);
    legend('MHE','Split MHE','SQP','Sensitivity');