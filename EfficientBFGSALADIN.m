clear all 
close all
clc
import casadi.*;

%% 一、加载数据及基础设置
% 加载保存的数据
    data = load('simulated_data.mat'); % 加载数据文件
    data1 = load('data1.mat'); % 加载数据文件
    data2 = load('data2.mat'); % 加载数据文件
    u_cl = data.u_cl; % 提取控制输入
    y_measurements_data = data.y_measurements; % 提取测量数据（无噪声）
    y_noise_data = data.y_noise; % 提取测量数据（有噪声）
    X_sol = data1.X_sol; % 提取MHE的解；
    x_opt = data2.x_opt;
    X_split = data2.X_split; % 提取Split MHE的解；
% 转换极坐标：笛卡尔坐标 (x_meas, y_meas)
    x_meas = y_measurements_data(:,1).*cos( y_measurements_data(:,2) );
    y_meas = y_measurements_data(:,1).*sin( y_measurements_data(:,2) );
    alpha  = y_measurements_data(:,2);

% 时间窗口设置
L = 25;       % 窗口长度(共L步, 即有L+1个状态)
N = 4;        % 将整个时间窗口拆分成N段子窗口
t   = floor(L/N);  % 每段子窗口的时长（L/N取整）
tN  = L - (N-1)*t;  % 最后一段的长度，补足剩余

T = zeros(1,N);  % 大小 N
   for i=1:(N-1)
       T(i) = t;    % 前 N-1 段都设成 t
   end
       T(N) = tN;   % 最后一段

Ts = 0.2;     % 采样时间(欧拉步长)
nX  = 3;      % 每个时刻的状态维度(x, y, theta)
nZa = 3;      % 每个子窗口的初始状态维度
nZb = 3;      % 每个子窗口的末端状态维度

n_states   = 3; % (x, y, theta)
n_controls = 2; % (v, omega)

% 初始状态和加权矩阵
x_init  = [0.1; 0.1; 0.0];             % 先验初值
P_init  = diag([1, 1, 0.1]);          % 先验权重
V       = diag([0.1, deg2rad(2)]);    % 测量噪声加权矩阵

%% 二、定义系统模型(与集中式相同)
% 定义动力学模型：x(k+1) = f(x(k), u(k))
x_sym = SX.sym('x'); 
y_sym = SX.sym('y'); 
th_sym= SX.sym('theta');
v_sym = SX.sym('v');
om_sym= SX.sym('omega');
rhs   = [ v_sym*cos(th_sym);
          v_sym*sin(th_sym);
          om_sym ];
f_model = Function('f_model',...
    {x_sym,y_sym,th_sym,v_sym,om_sym}, {rhs});  % 返回动力学函数

% 定义测量模型：h(x) = [ sqrt(x^2 + y^2); atan2(y, x) ]
r_sym  = SX.sym('r');
a_sym  = SX.sym('alpha');
meas_rhs = [ sqrt(x_sym^2 + y_sym^2+1e-8);
             atan2(y_sym, x_sym)];
h_model  = Function('h_model',{x_sym,y_sym,th_sym},{meas_rhs});  % 返回测量函数

%% 三、搭建子问题(局部问题)的符号结构
% 将整段时间1~L拆分成N段，确定每段覆盖的测量索引
timeIndices = zeros(N,2);  % 存储每个子窗口的测量区间索引
k_start = 1;
for i=1:(N-1)
    k_end = k_start + t -1;  % 当前子窗口的结束时刻
    timeIndices(i,:) = [k_start, k_end];  % 更新测量时刻区间
    k_start = k_end + 1;  % 下一段的起始时刻
end
k_end = k_start + tN;
timeIndices(N,:) = [k_start, k_end];  % 最后一段的时刻区间

% 在ALADIN中，每个子问题都有自己的决策变量X_i = [z_i^a; x_tilde_i; z_i^b]
Xall = SX([]);  % 全局决策变量Xall（包含所有子窗口的决策变量）
offsetIndex = zeros(N,1);  % 记录每个子窗口X_i在Xall中的起始位置

% 创建每个子窗口的符号决策变量并拼接到全局决策变量Xall中
for i=1:N
    Ti = T(i);  % 子窗口的时长
    timeIdx_i = timeIndices(i,:);  % 第 i 段的测量区间
    nX_tilde_i = (Ti-1)*nX;  % 子窗口中状态数量（内部时刻数）
    nXi = nZa + nX_tilde_i + nZb;  % 子窗口决策变量的维度
    
    % 定义每个子窗口的符号决策变量Xi
    Xi = SX.sym(['X_' num2str(i)], nXi, 1);  % 创建符号变量Xi
    offsetIndex(i) = length(Xall)+1;  % 记录Xi在Xall中的起始索引
    Xall = [Xall; Xi];  % 将Xi拼接到全局决策变量向量Xall中
end

% 构建耦合约束矩阵A_couple (维度: (N-1)*nZb 行, sum_i nXi 列)
couplingDim = (N-1)*nZb;  % 总的耦合约束维度
A_couple = zeros(couplingDim, length(Xall));  % 初始化耦合约束矩阵

rowOffset = 0;  % 记录当前耦合约束的填充位置偏移量
for i=1:(N-1)
    Ti   = T(i);  % 子窗口时长
    nX_tilde_i = (Ti-1)*nX;  % 子窗口内部状态数量
    idx_i   = offsetIndex(i);  % 当前子窗口的起始位置
    col_b_s = idx_i + (nZa + nX_tilde_i);   % z_i^b在Xall中的起始列
    col_b_e = col_b_s + nZb -1;
    
    idx_ip1 = offsetIndex(i+1);  % 下一个子窗口的起始位置
    col_a_s = idx_ip1;                     % z_{i+1}^a在Xall中的起始列
    col_a_e = col_a_s + nZa -1;
    
    rowRange = (rowOffset+1):(rowOffset+nZb);  % 当前耦合约束对应的行范围
    A_couple(rowRange, col_b_s:col_b_e) =  eye(nZb);  % 将 +I_nZb 放入
    A_couple(rowRange, col_a_s:col_a_e) = -eye(nZb);  % 将 -I_nZb 放入
    
    rowOffset = rowOffset + nZb;  % 更新填充位置偏移量
end

 % 提取每个子问题的 A_i 矩阵
    A_i = cell(N, 1);  % 存储每个子矩阵 A_i
    colStart = 1;  % 每个 A_i 在 A_couple 中的起始列

    for i = 1 : N
      % 计算当前 A_i 在 A_couple 中的结束列
      Ti = T(i);
      nX_tilde_i = (Ti-1) * nX;  % 当前子窗口的状态维度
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

    % 打印当前子问题的 Y_i 维度（调试用）
    % bfprintf('子问题 %d: Y_all{i} 维度为 %d x %d\n', i, length(Y_all{i}), 1);
end

%% 四、初始化(给定rho和初值等)，并准备迭代
rho = 25;  % 算法中的惩罚/正则化系数
lambda = zeros(couplingDim,1);  % 全局对偶变量(耦合约束的乘子)
% Y_all = cell(N,1);  % 存储每个子问题的解 Y_i
mu_all= cell(N,1);  % 每个子问题的局部对偶变量(针对动力学约束)


% 初始化每个子窗口的约束对偶变量 mu_i (针对动力学等式F_i(X_i)=0)
for i=1:N
    Ti = T(i);  % 获取当前子窗口的时长
    nX_tilde_i = (Ti-1)*nX;  % 当前子窗口的内部状态数量
    nXi = nZa + nX_tilde_i + nZb;  % 当前子窗口的决策变量维度
    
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

max_iter = 50;  % 外部迭代次数（可调）
tol = 1e-8;
x_temp4=[];

%% 五、外层迭代: 实现算法1 (Gauss-Newton ALADIN)
% for  iter =  1:10  % (iter < max_iter) && (deltaX_diff_max > tol)
    
  %% Step 2) 计算局部变量(灵敏度等): b_i, B_i, C_i
    % 通过 X_i^+ 计算子问题的梯度、Hessian和灵敏度矩阵
    b_all = cell(N,1);
    B_all = cell(N,1);
    C_all = cell(N,1);
    g_all = cell(N,1);
    H_all = cell(N,1);
    D_all = cell(N,1);
     
    G_all = cell(N,1);
    Q_all = cell(N,1);
    R_all = cell(N,1);
    
    fprintf('\n=== 计算灵敏度: b_i, B_i, C_i, 并做 Gauss-Newton Hessian 近似 ===\n');

    X_plus = cell(N,1);  % 存储本轮解出的 X_i^+


    T1=0;
    T2=0;
    T3=0;

for  iter =  1:max_iter  % (iter < max_iter) && (deltaX_diff_max > tol)
  
    % Step 1) 并行地解各局部NLP子问题，得到 X_i^+

    
    t1 =[];
  for i = 1:N
    

    fprintf('\n--- 调试: 准备调用 solveLocalNLP, 子问题 i = %d, iter = %d ---\n', i, iter);

    timeIdx_i = timeIndices(i,:);  % 取出子窗口 i 的起止测量时刻
    U_segment = u_cl(timeIdx_i(1) : timeIdx_i(2), :);

    A_i_numeric = double(A_i{i});  % 如果A_i是cell数组

    Ti = T(i);
    nX_tilde_i = (Ti - 1) * nX;
    [X_plus{i},t11] = solveLocalNLP(T,i, iter, lambda, rho, Y_all, A_i_numeric, N, x_init, P_init, timeIdx_i, x_meas, y_meas, h_model, V, nZa, nX_tilde_i, nZb,  nX, U_segment, f_model, Ts,y_measurements_data);

     t1=[t1,t11];

  end

   t1_max=max(t1);
   T1=T1+t1_max
        
  
     
    for i = 1:N


        [b_i, B_i, C_i,h_i,D_i] = evaluateLocalSensitivity(T,X_plus{i}, ...
                                    i, N, timeIndices, ...
                                    x_init, u_cl, ...
                                    f_model, Ts, ...
                                    x_meas, y_meas, ...
                                    h_model, V, P_init,L,y_measurements_data);
        b_all{i} = b_i;
        B_all{i} = B_i;
        C_all{i} = C_i;
        D_all{i} = D_i;

        % 计算g_i = B_i * b_i 和H_i = B_i * B_i^T (近似Gauss-Newton Hessian)
        g_all{i} = B_i*b_i; 
        % H_i   = B_i * B_i'; 

        Ti = T(i);  % 获取当前子窗口的时长
        nX_tilde_i = (Ti-1)*nX;  % 当前子窗口的内部状态数量
        nXi = nZa + nX_tilde_i + nZb;  % 当前子窗口的决策变量维度

        if iter == 1
            H_all{i}       = eye(size(B_i, 1));        % H0 = I
            g_prev_all{i}  = zeros(size(g_all{i}));    % 上一次梯度
            Y_prev_all{i}  = Y_all{i};                 % X_old
        else

            Hi = H_all{i};                        % 上次的 H

        % 计算步长 s 与梯度差 y
        S_i = X_plus{i} - Y_prev_all{i};   
        y_i = g_all{i}  - g_prev_all{i};   


        % 若步长或y太小，跳过 BFGS 更新（保留 Hi）
        if norm(S_i,2) <= 1e-12 || norm(y_i,2) <= 1e-12
           H_i = Hi;
        else

        % Powell 阻尼：计算 s^T H s 与 s^T y
        sHs = S_i' * (Hi * S_i);
        sTy = S_i' * y_i;

        % 曲率要大于0
        if sHs <= 0
           sHs = max(sHs, 1e-12);
        end

        % 根据条件决定是否阻尼
        if sTy > 0.2 * sHs
           sigma = 0.0;                     % 不阻尼：y_tilde = y_i
        else
           denom = sHs - sTy;
           if abs(denom) < 1e-12
              sigma = 0.0;                 
           else
              sigma = (0.2 * sHs - sTy) / denom;   % 0 <= sigma < 1
          
              sigma = min(max(sigma, 0.0), 1.0);
           end
        end

      % 形成阻尼后的 y_tilde
      y_tilde = y_i + sigma * (Hi * S_i - y_i);

        denom1 = S_i' * (Hi * S_i);
        denom1 = max(denom1, 1e-12);
        denom2 = S_i' * y_tilde;
        denom2 = max(denom2, 1e-12);

        % BFGS 更新公式
        H_i = Hi - (Hi * S_i * S_i' * Hi) / denom1 + (y_tilde * y_tilde') / denom2;

        % 对 H_temp 做特征值修正 
        H_i = regularizeH_reformulation(H_i);
        
        % 存储修正后的 Hessian
        H_all{i} = H_i;
        g_prev_all{i}  = g_all{i};
        Y_prev_all{i}  = X_plus{i};
        end
     end
    
    %% Step 3) 组装全局梯度/Hessian (对偶更新所需)
 
        
        % 计算H_i的逆
        H_i_inv = inv(H_all{i});
        % H_i_inv = double(H_i_inv);  % 将 H_i_inv 转换为 double 类型

        % 计算G_i, Q_i, R_i
        G_all{i} = A_i{i} * H_i_inv * A_i{i}';       % G_i
        Q_all{i} = A_i{i} * H_i_inv * C_all{i}';     % Q_i
        R_all{i} = C_all{i} * H_i_inv * C_all{i}';   % R_i
        
    end

 % 更新全局对偶变量 lambda
 
   q = zeros(couplingDim, 1);
        for i = 1:N
            q = q + (Q_all{i} * (inv(R_all{i})*C_all{i}) - A_i{i}) * inv(H_all{i})*g_all{i};%-Q_all{i} *inv(R_all{i})*D_all{i};
        end
        p = zeros(couplingDim, 1);
        for i = 1:N
            p = p + A_i{i} * X_plus{i};
        end
        p = p + q;
        
        G_sum = zeros(couplingDim, couplingDim);
        for i = 1:N
            G_sum = G_sum + G_all{i} - Q_all{i}*(inv(R_all{i})*Q_all{i}');
        end
        
        tic;

        lambda = inv(G_sum)*p;
    
        t2=toc;
        T2=T2+t2;

        % fprintf('[迭代 %d] 新lambda(前几项)=%s\n', iter, mat2str(lambda(1:5),3));

    % 更新每个子问题的局部原始解Y_i和对偶变量mu_i

    t3 =[];

    offset = 0;
    X_opt = [];
    for i = 1:N

        

        Ti = T(i);
        nX_tilde_i_local = (Ti - 1)*nX;
        nXi = nZa + nX_tilde_i_local + nZb;
        idx_start = offset+1;
        idx_end = offset+nXi;

        t3_start = tic;

        mu_all{i} = -R_all{i}\(C_all{i} * (H_all{i}\g_all{i}) + Q_all{i}' * lambda);%-D_all{i});
        delta_X_i{i} = -inv(H_all{i})*(g_all{i} + C_all{i}' * mu_all{i} + A_i{i}' * lambda);
          
        t3=[t3,toc];

        % 更新Y_i = X_i^+ - H_i^{-1} (g_i + C_i^T mu_i + A_i^T lambda)
        Y_all{i} = X_plus{i} + delta_X_i{i};

      

        X_opt = [X_opt; Y_all{i}];
        offset = offset + nXi;
    end

     t3_max=max(t3);
     T3=T3+t3_max
     
    x_split = zeros(L+1,3);  % L+1个时刻，每个时刻的(x, y, theta)
rowpos  = 1;  % 当前行索引
for i=1:N
    Ti = T(i);  % 获取当前子窗口的时长
    nX_tilde_i= (Ti-1)*3;  % 子窗口i的状态数量，表示每个时刻的x, y, theta状态
    nXi= 3 + nX_tilde_i + 3;  % 当前子窗口的总状态数量

    off = offsetIndex(i);  % 获取当前子窗口在X_opt中的起始索引
    Xi_opt = X_opt(off : off+nXi-1);  % 提取当前子窗口的优化结果

    % z_i^a
    zA = Xi_opt(1:3)';  % 提取子窗口的初始时刻状态
    x_split(rowpos,:) = zA;  % 将初始状态存入x_split中
    rowpos = rowpos + 1;     % 更新行索引

    % (Ti-1)个中间时刻状态
    for kk=1:(Ti-1)  % 遍历子窗口的每个中间时刻
        idx_local = 3 + (kk-1)*3;  % 计算当前时刻在Xi_opt中的起始位置
        xk = Xi_opt(idx_local+1 : idx_local+3)';  % 提取当前时刻的状态
        x_split(rowpos,:) = xk;   % 存入x_split
        rowpos = rowpos +1;       % 更新行索引
    end
    
    % z_i^b
    if i==N
        zB = Xi_opt(end-2:end)';  % 提取最后时刻状态z_i^b
        x_split(rowpos,:) = zB;   % 存入x_split
    end
end

     x_temp4 = [x_temp4, norm(x_split - X_split, inf)];
        
        % 可选：绘制收敛曲线
        figure(3)
        semilogy(x_temp4, 'LineWidth', 2)
        xlabel('Iteration')
        ylabel('||x_{split} - X_{split}||_\infty')
        title('Global Solution Convergence')
        grid on;
   
end  % 外层迭代结束

 BFGSALADIN_method_time = T1+T2+T3

% 将X_opt拆成每个时刻 (与前面Split MHE做法相同)
% x_split = zeros(L+1,3);  % L+1个时刻，每个时刻的(x, y, theta)
% rowpos  = 1;  % 当前行索引
% for i=1:N
%     Ti = T(i);  % 获取当前子窗口的时长
%     nX_tilde_i= (Ti-1)*3;  % 子窗口i的状态数量，表示每个时刻的x, y, theta状态
%     nXi= 3 + nX_tilde_i + 3;  % 当前子窗口的总状态数量
% 
%     off = offsetIndex(i);  % 获取当前子窗口在X_opt中的起始索引
%     Xi_opt = X_opt(off : off+nXi-1);  % 提取当前子窗口的优化结果
% 
%     % z_i^a
%     zA = Xi_opt(1:3)';  % 提取子窗口的初始时刻状态
%     x_split(rowpos,:) = zA;  % 将初始状态存入x_split中
%     rowpos = rowpos + 1;     % 更新行索引
% 
%     % (Ti-1)个中间时刻状态
%     for kk=1:(Ti-1)  % 遍历子窗口的每个中间时刻
%         idx_local = 3 + (kk-1)*3;  % 计算当前时刻在Xi_opt中的起始位置
%         xk = Xi_opt(idx_local+1 : idx_local+3)';  % 提取当前时刻的状态
%         x_split(rowpos,:) = xk;   % 存入x_split
%         rowpos = rowpos +1;       % 更新行索引
%     end
% 
%     % z_i^b
%     if i==N
%         zB = Xi_opt(end-2:end)';  % 提取最后时刻状态z_i^b
%         x_split(rowpos,:) = zB;   % 存入x_split
%     end
% end


% 绘图对比：与测量值/集中式MHE结果比较
tspan = (0:L)*Ts;

    figure; 
    subplot(311);
    plot(tspan,  y_noise_data(:,1).*cos(y_noise_data(:,2)), 'r','LineWidth',1.5); hold on;
    plot(tspan,X_sol(:,1),'g','linewidth',1.5); hold on
    plot(tspan,  X_split(:,1), 'b--','LineWidth',1.5);hold on
    plot(tspan,  x_split(:,1), 'K:','LineWidth',1.5);hold on
    axis([0 tspan(end) 0 1.8]); hold on % 设置 x-轴为时间，y-轴为 x 坐标的范围
    xlabel('time(s)'); ylabel('x(m)'); grid on; legend('Measurement','MHE','Split MHE','ALDAIN-MHE');

    subplot(312);
    plot(tspan,  y_noise_data(:,1).*sin(y_noise_data(:,2)), 'r','LineWidth',1.5); hold on;
    plot(tspan,X_sol(:,2),'g','linewidth',1.5); hold on
    plot(tspan,  X_split(:,2), 'b--','LineWidth',1.5);hold on
    plot(tspan,  x_split(:,2), 'K:','LineWidth',1.5);hold on
    axis([0 tspan(end) 0 1.8]); hold on % 设置 x-轴为时间，y-轴为 x 坐标的范围
    xlabel('time(s)'); ylabel('y(m)'); grid on; legend('Measurement','MHE','Split MHE','ALDAIN-MHE');

    subplot(313);
    plot(tspan,X_sol(:,3),'g','linewidth',1.5); hold on
    plot(tspan,  X_split(:,3), 'b--','LineWidth',1.5);hold on
    plot(tspan,  x_split(:,3), 'K:','LineWidth',1.5);hold on
    xlabel('time(s)'); ylabel('\theta(rad)'); grid on;
    axis([0 tspan(end) -pi/4 pi/2]);
    legend('MHE','Split MHE','ALADIN-MHE');
save('data7.mat','x_split','X_opt','x_temp4','BFGSALADIN_method_time');