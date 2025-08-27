function [t0, x0, u0] = shift(T, t0, x0, u,f) %定义一个函数 shift，输入参数为：T：采样时间。t0：当前时间。x0：当前状态。u：控制输入序列。f：动力学函数。输出参数：t0：更新后的时间。x0：更新后的状态。u0：更新后的控制输入序列。

% add noise to the control actions before applying it % 在应用控制输入之前，为控制动作添加噪声
con_cov = diag([0.005 deg2rad(2)]).^2; % 定义控制输入的协方差矩阵 con_cov，为控制输入 u 添加噪声。
con = u(1,:)' + sqrt(con_cov)*randn(2,1); % 在名义控制输入 u(1,:) 上加噪声，模拟现实中控制的不确定性。

% 根据系统动力学函数 f，用欧拉积分法更新状态 x0
st = x0; % 状态变量初始化：st 取当前状态 x0

f_value = f(st,con);  % 计算状态变化：使用动力学函数 f(st,con) 计算状态变化率 
st = st+ (T*f_value); % 更新状态：使用欧拉积分公式更新状态

% 更新状态和时间
x0 = full(st); % 将更新后的状态 st 转换为数值形式并赋值给 x0. full(st) 用于将 CasADi 符号变量转为普通数值
t0 = t0 + T; % 更新时间 t0 为当前时间加采样时间 T.时间更新用于推进仿真时序。

% 滚动控制序列
u0 = [u(2:size(u,1),:);u(size(u,1),:)]; % shift the control action % 将当前控制输入序列 u 的第一行移除，同时将最后一行重复添加到序列末尾,形成新的控制序列 u0​
  % u(2:size(u,1), :):从第二行到最后一行提取控制输入 u 的子矩阵。
  % u(size(u,1), :):取控制输入序列的最后一行 u(size(u,1),:)，表示最后一个时间步的控制输入。
end