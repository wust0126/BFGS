clear all 
close all
clc 

   % 引入 CasADi 库
    import casadi.*;

    % 加载保存的数据
    data = load('simulated_data.mat'); % 加载数据文件
    data1 = load('data1.mat'); % 加载数据文件
    u_cl = data.u_cl; % 提取控制输入
    y_measurements_data = data.y_measurements; % 提取测量数据（无噪声）
    y_noise_data = data.y_noise; % 提取测量数据（有噪声）
    X_sol = data1.X_sol; % 提取MHE的解；

    % 转换极坐标：笛卡尔坐标 (x_meas, y_meas)
    x_meas = y_measurements_data(:,1).*cos( y_measurements_data(:,2) );
    y_meas = y_measurements_data(:,1).*sin( y_measurements_data(:,2) );
    alpha  = y_measurements_data(:,2);
    
    % % 转换极坐标：笛卡尔坐标 (x_meas, y_meas)
    % x_meas = y_noise_data(:,1).*cos( y_noise_data(:,2) );
    % y_meas = y_noise_data(:,1).*sin( y_noise_data(:,2) );
    % alpha  = y_noise_data(:,2);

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
    meas_rhs = [ sqrt(x_sym^2 + y_sym^2+1e-8);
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
        k_end = k_start + t -1;  
        timeIndices(k,:) = [k_start, k_end]; % 表示第 k 子窗口覆盖的测量时刻区间
        k_start = k_end + 1;
    end
    % 最后一段
    k_end = k_start + tN ; 
    timeIndices(N,:) = [k_start, k_end];
    
    % 构建子窗口的决策变量、目标函数和动力学约束 
    idxU=1;  % 用于在u_cl中按段索引
F=[];
    % zA_i=[];
    for i = 1:N
        Ti = T(i); % 子窗口时长
        timeIdx_i = timeIndices(i,:);  % 第 i 段的测量区间
         
        % 计算子窗口内部状态的总维度
        nX_tilde_i = (Ti-1)  * nX;    % 子窗口内部有 (Ti -1) 个状态，每个状态维度为 nX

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
        
        zA_i = Xi(1 : nZa); % 从 Xi 中提取初始时刻的边界状态 z_i^a
         % xT = Xi(nZa+1 : nZa + Ti*n_states); % 从 Xi 中提取子窗口内的中间时刻成内部状态 x_tilde_i
        zB_i = Xi(end-nX+1:end); % 从 Xi 中提取末端时刻的边界状态 z_i^b
        % 构建第 i 个子窗口的目标函数 J_i(X_i) 
        % 调用自定义函数 localObj_i 计算子窗口的目标函数
        OBJ_i = localObj_i(T,Xi, i, N, x_init, P_init, timeIdx_i, x_meas, y_meas, h_model, V,y_measurements_data);
        % 将子窗口的目标函数累加到全局目标函数 OBJ 中
        OBJ  = OBJ + OBJ_i;
        
        % 构建第 i 个子窗口的动力学约束 F_i(X_i) = 0 
        % 从u_cl中取出该子窗口对应的 (Ti-1) 个控制
        U_segment = u_cl( timeIndices(i,1):(timeIndices(i,2)), : ); 

        % 调用自定义函数 localDyn_i 构建子窗口的动力学约束
        Fi = localDyn_i( Xi, i, N, nZa, nX_tilde_i, nZb, timeIdx_i, T, x_init, nX, U_segment, f_model, Ts,xTilde_i );
F=[F;Fi];
        % 将动力学约束添加到全局约束列表 G 中
        G  = {G{:}, Fi};    
     
      
        % Constraints = zA_i -xTilde_i(1:3);
        % 
        % G   = {G{:}, Constraints};
   
        idxU= idxU + (Ti-1);  % 往后移动 (Ti-1) 步, 用于下个子窗口
    end
 
    F_func = Function(['F_func_' num2str(i)], {Xall}, {F});


    % 构建耦合约束 sum_i A_i * X_i = 0
    couplingDim = (N-1) * nZb;   % 总耦合约束的维度，每对相邻子窗口贡献 nZb 个等式
    A_couple = zeros(couplingDim, length(Xall)); % 构造一个数值矩阵
    rowOffset = 0;    % 当前耦合约束向量的填充位置偏移量，用来记录当前正在处理哪一行（对应哪对子窗口）的耦合方程。
    for i = 1:(N-1)
        Ti   = T(i);  % 子窗口时长
        Ti1  = T(i+1);
        
        % 获取第 i 个子窗口的末端状态 z_i^b
        idx_i = offsetIndex(i);      % 第 i 个子窗口 X_i 在 Xall 中的起始索引
        nX_tilde_i = (Ti-1 )* nX;  % 子窗口内部有 (Ti -1) 个状态，每个状态维度为 nX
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
   
     % 提取每个子问题的 A_i 矩阵
    A_i = cell(N, 1);  % 存储每个子矩阵 A_i
    colStart = 1;  % 每个 A_i 在 A_couple 中的起始列

    for i = 1 : N
      % 计算当前 A_i 在 A_couple 中的结束列
      Ti = T(i);
      nX_tilde_i = (Ti-1)  * nX;  % 当前子窗口的状态维度
      nXi = nZa + nX_tilde_i + nZb;  % 计算当前子窗口的决策变量维度
      colEnd = colStart + nXi - 1;  % 当前 A_i 在 A_couple 中的结束列
    
      A_i{i} = A_couple(:, colStart:colEnd);  % 提取第 i 个 A_i
      colStart = colEnd + 1;  % 更新下一个 A_i 的起始列
    end

    % 将耦合约束添加到全局约束列表 G 中
    G   = {G{:}, couplingConstr};

    % 将所有约束从单元格列表合并成一个全局约束向量
    G_all = vertcat(G{:});

    % 搭建 CasADi 的 NLP 结构并创建求解器
    % 定义参数 
    P = SX.sym('P', 2 , (L + 1) + L); % 定义参数矩阵 P，大小为 2×(NMHE+NMHE+1) % parameters (include r and alpha measurements as well as controls measurements) % 包括范围 r、方位角 α 的测量值，以及控制输入。

    tic;  % 记录时间
    % 定义 NLP 结构，包括决策变量向量 Xall、目标函数 OBJ 和约束 G_all
    nlp = struct('x', Xall, 'f', OBJ, 'g', G_all, 'p',P);
    
    % 设置求解器选项
    opts = struct;
    opts.ipopt.print_level = 3;     % 设置 IPOPT 的打印级别 (0: 不打印, 3: 打印详细信息)
    % opts.ipopt.max_iter    = 2000;  % 设置最大迭代次数为 2000
    % opts.ipopt.tol         = 1e-8;  % 设置优化精度容忍度
    
    % 创建 NLP 求解器对象
    solver = nlpsol('solver','ipopt', nlp, opts);
   
    % 使用测量值初始化控制和状态变量
    U0 = u_cl(1:L,:);   % 大小 25 x 2

    % 给全局决策变量向量 Xall 一个初始猜测 x0
    x0 = zeros(length(Xall),1);
    
    % 初始化x0
    % 这里先设定所有子窗口的初始/内部/末端状态，
    % 根据 timeIndices(i,:) 确定测量对应哪个时刻, 
    % 再把 (x_meas, y_meas) 写进 x0 对应位置。
    for i = 1:N
        % 找到子窗口 i 的测量时刻区间 [k_start, k_end]
        k_start = timeIndices(i,1);
        k_end   = timeIndices(i,2);
        Ti = T(i); 

        % 子窗口 i 的决策向量结构:X_i = [z_i^a ; x_1 ; ...; x_(Ti-1); z_i^b]
        nX_tilde_i = (Ti-1)*nX;
        off_i = offsetIndex(i);  % X_i 在 x0 中的起始索引

        % 往 x0 里填入测量得到的 x,y, 并令 theta = 0
        % z_i^a 对应测量时刻 k_start
        x0(off_i + 0) = x_meas(k_start);
        x0(off_i + 1) = y_meas(k_start);
        x0(off_i + 2) = 0;   

        % 对内部 Ti 个时刻
        for k = 1 : Ti-1
            % 在 X_i 中的索引
            idxVar = off_i + nZa + (k-1)*nX;  
            measIdx=  k_start+k;  % 对应的测量时刻
            x0(idxVar + 0) = x_meas(measIdx);
            x0(idxVar + 1) = y_meas(measIdx);
            x0(idxVar + 2) = 0;    % 同样设为 0
        end

        % z_i^b 对应测量时刻 k_end
        if i<N
        idxVarEnd = off_i + nZa + nX_tilde_i;  % z_i^b 起始位置
        x0(idxVarEnd + 0) = x_meas(k_end+1);
        x0(idxVarEnd + 1) = y_meas(k_end+1);
        x0(idxVarEnd + 2) = 0;
        end

         if i==N
        idxVarEnd = off_i + nZa + nX_tilde_i;  % z_i^b 起始位置
        x0(idxVarEnd + 0) = x_meas(k_end);
        x0(idxVarEnd + 1) = y_meas(k_end);
        x0(idxVarEnd + 2) = 0;
        end
        
     

    end
    
    % 约束上下界，所有约束均为等式约束，即 g = 0
    lbg = zeros(length(G_all),1);    % 约束下界全设为0
    ubg = zeros(length(G_all),1);    % 约束上界全设为0
  
    % 设置优化参数
    r=1; % 起始时间步
    p = [y_noise_data(r:r+L,:)',u_cl(r:r+L-1,:)']; % 设置优化问题的参数 p：包括测量值 r,α 和控制输入 [v,ω]。

    % 调用求解器求解 
    sol = solver('x0',  x0, 'lbg', lbg, 'ubg', ubg,'p',p);
    
    % 取出求解结果
    x_opt = full(sol.x);   % 最优解的决策变量向量
    % f_opt = full(sol.f);   % 最优目标函数值
    dynamic_num=full(F_func(x_opt));
    % 解析解, 并绘图对比
    % 将各子窗口的解拼成全局轨迹
    X_split = zeros(L+1,3);  % L+1 个时刻, each row (x,y,theta)
    rowpos  = 1;  % 当前行索引
for i=1:N
    Ti = T(i);  % 获取当前子窗口的时长
    nX_tilde_i= (Ti-1)*3;  % 子窗口i的状态数量，表示每个时刻的x, y, theta状态
    nXi= 3 + nX_tilde_i + 3;  % 当前子窗口的总状态数量

    off = offsetIndex(i);  % 获取当前子窗口在X_opt中的起始索引
    Xi_opt = x_opt(off : off+nXi-1);  % 提取当前子窗口的优化结果

    % z_i^a
    zA = Xi_opt(1:3)';  % 提取子窗口的初始时刻状态
    X_split(rowpos,:) = zA;  % 将初始状态存入x_split中
    rowpos = rowpos + 1;     % 更新行索引

    % (Ti-1)个中间时刻状态
    for kk=1:(Ti-1)  % 遍历子窗口的每个中间时刻
        idx_local = 3 + (kk-1)*3;  % 计算当前时刻在Xi_opt中的起始位置
        xk = Xi_opt(idx_local+1 : idx_local+3)';  % 提取当前时刻的状态
        X_split(rowpos,:) = xk;   % 存入x_split
        rowpos = rowpos +1;       % 更新行索引
    end
    
    % z_i^b
    if i==N
        zB = Xi_opt(end-2:end)';  % 提取最后时刻状态z_i^b
        X_split(rowpos,:) = zB;   % 存入x_split
    end
end

    toc
    
    % 绘图
    tspan = (0:L)*Ts;

    figure; 
    subplot(311);
    plot(tspan,  y_noise_data(:,1).*cos(y_noise_data(:,2)), 'r','LineWidth',1.5); hold on;
    plot(tspan,X_sol(:,1),'g','linewidth',1.5); hold on
    plot(tspan,  X_split(:,1), 'b--','LineWidth',1.5);hold on
    axis([0 tspan(end) 0 1.8]); hold on % 设置 x-轴为时间，y-轴为 x 坐标的范围
    xlabel('time(s)'); ylabel('x(m)'); grid on; legend('Measurement','MHE','Split MHE');

    subplot(312);
    plot(tspan,  y_noise_data(:,1).*sin(y_noise_data(:,2)), 'r','LineWidth',1.5); hold on;
    plot(tspan,X_sol(:,2),'g','linewidth',1.5); hold on
    plot(tspan,  X_split(:,2), 'b--','LineWidth',1.5);hold on
    axis([0 tspan(end) 0 1.8]); hold on % 设置 x-轴为时间，y-轴为 x 坐标的范围
    xlabel('time(s)'); ylabel('y(m)'); grid on; legend('Measurement','MHE','Split MHE');

    subplot(313);
    plot(tspan,X_sol(:,3),'g','linewidth',1.5); hold on
    plot(tspan,  X_split(:,3), 'b--','LineWidth',1.5);hold on
    xlabel('time(s)'); ylabel('\theta(rad)'); grid on;
    axis([0 tspan(end) -pi/4 pi/2]);
    legend('MHE','Split MHE');
save('data2.mat','X_split','x_opt');
    