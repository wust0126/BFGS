% 定义子窗口的动态约束  F_i(X_i) = 0
function Fi = localDyn_i( Xi, i, N, nZa, nX_tilde_i, nZb, timeIdx_i, T, x_init, nX, U_segment, f_model, Ts, xTilde_i )
    % localDyn_i：构建第 i 个子窗口的动力学约束 F_i(X_i) = 0
    % 输入参数：
    %   Xi：第 i 个子窗口的决策变量向量 [z_i^a; x_tilde_i; z_i^b]
    %   i：子窗口编号
    %   N：将整个时间窗口分成 N=4 个子窗口
    %   nZa：初始边界状态 z_i^a 的维度
    %   nX_tilde_i：子窗口内部状态 x_tilde_i 的总维度
    %   nZb：末端边界状态 z_i^b 的维度
    %   timeIdx_i：第 i 段的测量区间
    %   Ti：每个子窗口的离散时刻数
    %   x_init：先验初始状态
    %   nX：系统状态向量 x 的维度
    %   U_segment：从u_cl中取出该子窗口对应的 (Ti-1) 个控制
    %   f_model：定义动力学方程
    %   Ts: 采样时间(欧拉步长)
    % 输出参数：
    %   Fi：第 i 个子窗口的动力学约束向量
   
    import casadi.*;
    % 拆解决策变量 Xi 为 z_i^a, x_tilde_i, z_i^b
    k_start  = timeIdx_i(1);  % 获取第 i 个子窗口的起始时刻索引
    k_end    = timeIdx_i(2);  % 获取第 i 个子窗口的结束时刻索引
    Ti=T(i);
    zAi   = Xi(1 : nZa);   % 从 Xi 中提取初始时刻的边界状态 z_i^a
    xTilde_i = Xi(nZa+1 : nZa + nX_tilde_i);  % 从 Xi 中提取子窗口内的中间时刻成内部状态 x_tilde_i
    zBi   = Xi(end-nX+1:end); % 从 Xi 中提取末端时刻的边界状态 z_i^b
   
    % if i < N
    %     % 这里假设 Xi = [ z_i^a; x_tilde_i; z_i^b ]
    %     zBi = Xi(end - nZb + 1 : end);  
    % else
    %     % 这里假设 i=N 时就没有单独的 z_N^b
    %     zBi = [];  % 或者看自己需求，如果仍然定义了 z_N^b，就需相应修改
    % end

    xTilde_i_mat = reshape(xTilde_i, nX, (length(xTilde_i)/nX))';  % reshape 后为 (Ti-1) x nX
    

    % 初始化动力学约束向量 Fi 
    Fi = SX(nX * Ti, 1);    % 动力学约束总维度为 nX * Ti，即每个时刻的约束总和
    

    % 构建第一个时刻的动力学约束: x(1) - f(x(0)) = 0 
    x1   = zAi;                 % x(1) 为子窗口的初始边界状态 z_i^a
    x2   = xTilde_i_mat(1,:)';  % x(2) 为第一个内部时刻的状态向量
    u1 = U_segment(1,:)';       % 第一个时刻的控制输入，维度为(nU x 1)
    f_val = f_model(x1(1),x1(2),x1(3), u1(1),u1(2)); % 通过动力学模型计算系统状态变化
    Fi(1:nX) = x2 - ( zAi + Ts*f_val ); % 构建第一个时刻的动力学约束：x(1) - f(x(0)) = 0
    
    % 构建中间时刻的动力学约束: x(k+1) - [ x(k) + Ts*f(x(k),u(k)) ] = 0
    for k = 2 : Ti-1 % 从第 2 到 Ti-1 时刻，构建每个中间时刻的约束
        xk  = xTilde_i_mat(k-1,:)';    % 第 k 个时刻的状态 x(k)
        xk1 = xTilde_i_mat(k,:)';  % 第 k+1 个时刻的状态 x(k+1)
        uk  = U_segment(k,:)';     % 获取第 k+1 时刻的控制输入 uk
        f_val = f_model(xk(1),xk(2),xk(3), uk(1),uk(2)); % 通过动力学模型计算状态变化
        Fi((k-1)*nX+1 : k*nX) = xk1 - (xk + Ts * f_val); % 构建每个时刻的动力学约束：x(k+1) - [ x(k) + Ts*f(x(k),u(k)) ] = 0
    
    end
    

    % 构建末端时刻的动力学约束:  z_i^b - x(Ti) = 0
    k = Ti; % 最后一个时刻的索引
    xk  = xTilde_i_mat(k-1,:)'; % 获取最后一个时刻的状态 x(Ti)
    uk   = U_segment(k,:);  % 获取最后时刻的控制输入 

    f_val= f_model(xk(1),xk(2),xk(3), uk(1),uk(2));    % 通过动力学模型计算状态变化

    Fi((Ti-1)*nX+1 : Ti*nX) = zBi - (xk + Ts * f_val); % 构建末端时刻的动力学约束：z_i^b - x(Ti) = 0

end


%     % 取子窗口中“最后一个内部状态” x(Ti-1) => 即 x(k_end-1)
%     x_last_int  = xTilde_i_mat(Ti - 1, :)';  
%     % 对应的控制输入 => u_{k_end-1}
%     u_last      = U_segment(Ti - 1, :)';    
% 
%     f_val_last  = f_model(x_last_int(1), x_last_int(2), x_last_int(3), ...
%                           u_last(1), u_last(2));
% 
%     if i < N
%         % 公式(7) 的末端： z_i^b
%         Fi((Ti-1)*nX+1 : Ti*nX) = zBi - ( x_last_int + Ts * f_val_last );
%     else
%         % 公式(8) 的末端： x_l  (此时可以不定义 z_i^b)
%         % 注意：若实际上仍然带有 z_N^b，就需要用 z_N^b = x_l；视文献/工程具体需求而定
%         Fi((Ti-1)*nX+1 : Ti*nX) = xTilde_i_mat(end, :)' - ...
%                                   ( x_last_int + Ts * f_val_last );
%     end
% end

