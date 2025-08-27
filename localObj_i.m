function OBJ_i = localObj_i( T,Xi, i, N, x_init, P_init, timeIdx_i, x_meas, y_meas, h_model, V,y_measurements_data  )
   % Xi: [z_i^a; x_1; ...; x_(Ti-1); z_i^b]
   % i: 当前子窗口编号 i (1..N)
   % N: 子窗口总数
   % x_init: 先验初始状态(仅在 i=1 时使用)
   % P_init: 先验加权(仅在 i=1 时使用)
   % timeIdx_i: [k_start, k_end], 表示该子窗口覆盖的测量/时间索引
   % x_meas: 全局测量(无噪声)的 x 坐标序列
   % y_meas: 全局测量(无噪声)的 y 坐标序列
   % h_model: 测量函数
   % V: 测量噪声加权, 用于 0.5*(diff')*inv(V)*(diff)

%-----------------------------------------------------------------------
% 【功能】根据文献中的公式(4),(5),(6)，对 "子窗口 i" 构造其目标函数:
%   - 当 i=1 (首窗口)  => 公式(4):
%         1) 先验: z_1^a 与 x_init 的差
%         2) 首端: z_1^a 与测量 y_{l-L}
%         3) 中间: x_1.. x_(T-1) 与时刻 k_start+1..k_end-1 的测量
%         4) 末端: z_1^b 与测量 y_{l-L+t}
%   - 当 2 <= i <= N-1 (中间窗口) => 公式(5)
%         1) 首端: z_i^a 与 y_{...}
%         2) 中间: ...
%         3) 末端: z_i^b 与 y_{...}
%   - 当 i=N (末窗口) => 公式(6)
%         1) 首端: z_N^a 与 y_{...}
%         2) 中间: ...
%         3) 末端: z_N^b 与 y_{...} (或 y_l), 视文献具体

%-----------------------------------------------------------------------
    import casadi.*;

    k_start = timeIdx_i(1); % 获取第 i 个子窗口的起始时刻索引
    k_end   = timeIdx_i(2); % 获取第 i 个子窗口的结束时刻索引 
    Ti      = T(i);  % 该子窗口包含 Ti 个离散时刻
    n_states= 3;      % (x,y,theta)
    nZa = 3;          % z_i^a 的维度
    nZb = 3;          % z_i^b 的维度
    nX  = 3;        % 系统状态向量 x 的维度 (例如，x 、y 和θ的坐标)

    zA = Xi(1 : nZa); % 从 Xi 中提取初始时刻的边界状态 z_i^a
    xT = Xi(nZa+1 : nZa + (Ti-1)*n_states); % 从 Xi 中提取子窗口内的中间时刻成内部状态 x_tilde_i
    zB = Xi(end-nX+1:end); % 从 Xi 中提取末端时刻的边界状态 z_i^b

    % 将 xT 重塑为矩阵形式，每行为一个内部时刻的状态向量
    % xT_mat(k,:) 表示第 k 个内部时刻的状态向量
    % 大小为 (Ti -1) x n_states
    xT_mat = reshape(xT, n_states, Ti-1)';

    % 目标函数初值
    OBJ_i = 0;

    % i=1  公式(4) 
    if i == 1
        % 先验: z_1^a 与 x_init 
        diffInit = zA - x_init; 
        OBJ_i    = OBJ_i + 0.5 * diffInit' * inv(P_init) * diffInit;

        % 首端测量: z_1^a 与 y_{l-L}
        %  y_{l-L} 对应 k_start
        %  (r,alpha)
        meas_rA = y_measurements_data(k_start,1);
        meas_aA = y_measurements_data(k_start,2);
        hA      = h_model(zA(1), zA(2), zA(3));    % => [rA; aA]
        diffA   = [meas_rA; meas_aA] - hA;
        OBJ_i   = OBJ_i + 0.5* diffA'*inv(V)* diffA;

        % 中间时刻: x(k_start+1..k_end-1)
        OBJ_i = OBJ_i + addMiddleStates(T,zA, xT_mat, zB, ...
                                        k_start, k_end, ...
                                        x_meas, y_meas, h_model, V,y_measurements_data,i,N);

        % % 末端测量: z_1^b 与 y_{l-L+t}
        % meas_rB = y_measurements_data(k_end+1,1);
        % meas_aB = y_measurements_data(k_end+1,2);
        % hB      = h_model(zB(1), zB(2), zB(3));
        % diffB   = [meas_rB; meas_aB] - hB;
        % OBJ_i   = OBJ_i + 0.5* diffB'*inv(V)* diffB;

        return; 
    end

    % i = 2...N-1  
    if (i>1) && (i < N)
        % 首端测量: z_i^a 与 y_{l-L+(i-1)*t}
        meas_rA =  y_measurements_data(k_start,1);
        meas_aA = y_measurements_data(k_start,2);
        hA      = h_model(zA(1), zA(2), zA(3));
        diffA   = [meas_rA; meas_aA] - hA;
        OBJ_i   = OBJ_i + 0.5 * diffA'*inv(V)* diffA;

        % 中间时刻: x(k_start+1..k_end-1)
        OBJ_i = OBJ_i + addMiddleStates(T,zA, xT_mat, zB, ...
                                        k_start, k_end, ...
                                        x_meas, y_meas, h_model, V,y_measurements_data,i,N);
        
        % % 末端测量: z_i^b 与 y_{l-L + it}
        % meas_rB = y_measurements_data(k_end+1,1);
        % meas_aB = y_measurements_data(k_end+1,2);
        % hB      = h_model(zB(1), zB(2), zB(3));
        % diffB   = [meas_rB; meas_aB] - hB;
        % OBJ_i   = OBJ_i + 0.5* diffB'*inv(V)* diffB;

        return;
    end

    % i=N  公式(6) 
    if i == N
        % 首端测量: z_N^a 与 y_{l-L+(N-1)*t}
        meas_rA =  y_measurements_data(k_start,1);
        meas_aA = y_measurements_data(k_start,2);
        hA      = h_model(zA(1), zA(2), zA(3));
        diffA   = [meas_rA; meas_aA] - hA;
        OBJ_i   = OBJ_i + 0.5 * diffA'*inv(V)* diffA;

        % 中间时刻
        OBJ_i = OBJ_i + addMiddleStates(T,zA, xT_mat, zB, ...
                                        k_start, k_end, ...
                                        x_meas, y_meas, h_model, V,y_measurements_data,i,N);


        % 末端测量: z_i^b 与 y_{l-L + it}
         meas_rB = y_measurements_data(k_end,1);
         meas_aB = y_measurements_data(k_end,2);
         hB      = h_model(zB(1), zB(2), zB(3));
         diffB   = [meas_rB; meas_aB] - hB;
         OBJ_i   = OBJ_i + 0.5* diffB'*inv(V)* diffB;

        return;
    end

end % end of localObj_i

%% 辅助函数: 处理子窗口内部时刻 (k_start+1..k_end-1) 的测量残差

function sumMid = addMiddleStates(T,zA, xT_mat, zB, ...
                                  k_start, k_end, ...
                                  x_meas, y_meas, ...
                                  h_model, V,y_measurements_data,i,N)
%----------------------------------------------------------------------
% 用于对子窗口内的每个时刻做测量残差
% x(k_start)=zA, x(k_end)=zB, 
% 中间 (k_start+1..k_end-1) => xT_mat(1..(Ti-1)-1,:)
% 其中 Ti = k_end - k_start +1
%
% 返回: sumMid => 所有中间时刻 0.5*(diff')*inv(V)*(diff) 的累加
%----------------------------------------------------------------------

    sumMid = 0;
    Ti = T(i);
    for kk = 1 : Ti-1
       
        xk = xT_mat(kk,:)'; % x(k_start+kk)
 
        % Step2: 生成测量 (r,alpha) 
      
        meas_r = y_measurements_data(k_start+kk,1);
        meas_a = y_measurements_data(k_start+kk,2);

        % Step3: 计算预测测量 h(xk), 与真实测量对比
        h_val  = h_model(xk(1), xk(2), xk(3));  % [r; alpha]
        diff   = [meas_r; meas_a] - h_val;

        % Step4: 加入到目标
        sumMid = sumMid + 0.5 * diff'*inv(V)*diff;
    end

   % if i == N
   %      % 额外计算时刻 k_start+Ti (也就是 k_end) 的测量
   %      meas_r = y_measurements_data(k_start + Ti-1, 1);
   %      meas_a = y_measurements_data(k_start + Ti-1, 2);
   % 
   %      % 这里使用 zB(或称 zib) 的状态
   %      h_val = h_model(zB(1), zB(2), zB(3));  % [r; alpha]
   %      diff  = [meas_r; meas_a] - h_val;
   % 
   %      % 将该残差也加入到总的目标函数中
   %      sumMid = sumMid + 0.5 * diff' * inv(V) * diff;
   %  end


end

