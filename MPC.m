% first casadi test for mpc fpr mobile robots

%清理工作空间、关闭所有图形窗口并清屏。确保之前的变量、图形和输出不会干扰当前代码执行。

% CasADi v3.1.1
% addpath('C:\Users\mehre\OneDrive\Desktop\CasADi\casadi-windows-matlabR2016a-v3.4.5')
% CasADi v3.5.5
import casadi.*

% MPC问题设置
  % 定义MPC的基本参数：采样时间、预测步数和机器人尺寸
T = 0.2; %[s] % 控制周期（采样时间）
N = 20; % prediction horizon  % （预测时域的步数（预测长度）
rob_diam = 0.3; % 机器人直径，用于绘图或避障

  % 控制输入约束：设置线速度和角速度的最大值和最小值，防止超过物理限制
v_max = 0.6; v_min = -v_max; % 线速度上下限
omega_max = pi/4; omega_min = -omega_max; % 角速度上下限

  % 定义状态变量
x = SX.sym('x'); y = SX.sym('y'); theta = SX.sym('theta'); % 定义状态变量x,y,θ，分别表示位置和朝向
states = [x;y;theta]; n_states = length(states); % n_states为状态维度，这里为3
  
  %  定义控制变量
v = SX.sym('v'); omega = SX.sym('omega'); % 定义控制变量v,omega,分别表示线速度和角速度
controls = [v;omega]; n_controls = length(controls); % n_controls为控制维度，这里为2
   
  % 定义系统模型
rhs = [v*cos(theta);v*sin(theta);omega]; % system r.h.s % 定义机器人运动学模型的状态转移方程。
f = Function('f',{states,controls},{rhs}); % nonlinear mapping function f(x,u) % 非线性映射函数f(x,u) % 使用CasADi.Function封装成函数f，方便后续调用。
 
  %决策变量与约束
U = SX.sym('U',n_controls,N); % Decision variables (controls) % 控制输入矩阵（维度为2×N）
P = SX.sym('P',n_states + n_states); % parameters (which include at the initial state of the robot and the reference state) % 参数向量，包含初始状态和目标状态  
X = SX.sym('X',n_states,(N+1)); % A vector that represents the states over the optimization problem. % 优化问题中状态的向量。% 状态矩阵（维度为3×(N+1)）
    
  % 定义目标函数
obj = 0; % Objective function % 初始化目标函数
g = [];  % constraints vector % 初始化约束条件

Q = zeros(3,3); % weighing matrices (states) % 初始化状态权重矩阵，创建一个3乘3的全零矩阵
Q(1,1) = 1;Q(2,2) = 5;Q(3,3) = 0.1; % 矩阵Q对状态误差赋予权重：Q(1,1)：对x方向误差的权重为1。Q(2,2)：对y方向误差的权重为5。Q(3,3)：对角度theta误差的权重为0.1。
R = zeros(2,2); % weighing matrices (controls) % 初始化控制权重矩阵，创建一个2乘2的全零矩阵
R(1,1) = 0.5; R(2,2) = 0.05; % 矩阵R对控制输入赋予权重：R(1,1)：对线速度v的控制代价权重为0.5。R(2,2)：对角速度omega的控制代价权重为0.05。
 
  % 定义约束条件
st  = X(:,1); % initial state % 初始状态，
g = [g;st-P(1:3)]; % initial condition constraints % 初始状态约束：优化问题从当前状态开始，第一个状态必须等于初始状态

for k = 1:N
    st = X(:,k);  con = U(:,k); % 当前状态和控制，表示第k个时间步的状态[x,y,θ]，第k个时间步的控制输入 [v,ω]。
    obj = obj+(st-P(4:6))'*Q*(st-P(4:6)) + con'*R*con; % calculate obj
    st_next = X(:,k+1); % 下一个状态
    f_value = f(st,con); % 状态转移
    st_next_euler = st+ (T*f_value); % 使用欧拉积分计算状态
    g = [g;st_next-st_next_euler]; % compute constraints % 添加状态转移约束
end

  % make the decision variable one column  vector % 将决策变量转换为单列向量。
OPT_variables = [reshape(X,3*(N+1),1);reshape(U,2*N,1)]; % 将决策变量 X（状态矩阵）和 U（控制输入矩阵）展平为单列向量，并拼接成一个完整的决策变量向量。

  % 定义非线性规划问题 
nlp_prob = struct('f', obj, 'x', OPT_variables, 'g', g, 'p', P); % 定义非线性规划（NLP）问题。
 
  % 求解器设置
opts = struct;
opts.ipopt.max_iter = 2000; % 最大迭代次数
opts.ipopt.print_level =0;%0,3 % 打印等级（0为无输入，3为详细输入）
opts.print_time = 0; % 是否显示求解器时间
opts.ipopt.acceptable_tol =1e-8; % 可接受的最优容忍度
opts.ipopt.acceptable_obj_change_tol = 1e-6; % 目标函数变化容忍度

solver = nlpsol('solver', 'ipopt', nlp_prob,opts); % 创建名为 solver 的非线性规划求解器，使用 Ipopt 算法。

  % 初始化约束边界
args = struct;

args.lbg(1:3*(N+1)) = 0; % 等式约束的下界
args.ubg(1:3*(N+1)) = 0; % 等式约束的上界

  % 设置状态变量的边界
args.lbx(1:3:3*(N+1),1) = -2; %state x lower bound % x 状态的下界
args.ubx(1:3:3*(N+1),1) = 2; %state x upper bound % x 状态的上界
args.lbx(2:3:3*(N+1),1) = -2; %state y lower bound % y 状态的下界
args.ubx(2:3:3*(N+1),1) = 2; %state y upper bound% y 状态的上界
args.lbx(3:3:3*(N+1),1) = -inf; %state theta lower bound % theta 状态的下界
args.ubx(3:3:3*(N+1),1) = inf; %state theta upper bound % theta 状态的上界

  % 设置控制输入的边界
args.lbx(3*(N+1)+1:2:3*(N+1)+2*N,1) = v_min; %v lower bound % v 的下界
args.ubx(3*(N+1)+1:2:3*(N+1)+2*N,1) = v_max; %v upper bound % v 的上界
args.lbx(3*(N+1)+2:2:3*(N+1)+2*N,1) = omega_min; %omega lower bound % omega 的下界
args.ubx(3*(N+1)+2:2:3*(N+1)+2*N,1) = omega_max; %omega upper bound % omega 的上界
%----------------------------------------------
% ALL OF THE ABOVE IS JUST A PROBLEM SET UP % 以上所有内容仅仅是问题的设置部分。


% THE SIMULATION LOOP SHOULD START FROM HERE % 仿真主循环应从这里开始。
%-------------------------------------------
  % 初始设置 初始化机器人的位置和方向，将当前状态记录到轨迹历史变量中。
t0 = 0; % 仿真初始时间为0
x0 = [0.1 ; 0.1 ; 0.0]; % initial condition. % 机器人初始状态（位置 x,y 和方向 θ）
xs = [1.5 ; 1.5 ; 0.0]; % Reference posture. % 目标参考状态。
xx(:,1) = x0; % xx contains the history of states % 存储状态历史，用于记录轨迹。
t(1) = t0; % 时间历史的存储

  % 控制与状态变量的初始化
u0 = zeros(N,2); % two control inputs for each robot % 每个机器人有两个控制输入。% 初始化控制输入矩阵 U，所有值为 0。
X0 = repmat(x0,1,N+1)'; % initialization of the states decision variables % 状态决策变量的初始化。 % 初始化状态预测矩阵 X，所有时间步的状态初始值都设为x0。
sim_tim = 20; % total sampling times % 仿真总时间为 20 秒。

  % Start MPC 主仿真循环
mpciter = 0; % MPC迭代计数器。
xx1 = []; % 记录预测轨迹。
u_cl=[]; % 记录应用的控制输入。

% the main simulaton loop... it works as long as the error is greater
% than 10^-6 and the number of mpc steps is less than its maximum
% value.
tic % 开始计时，用于后续计算整个仿真运行时间。
% while(norm((x0-xs),2) > 0.05 && mpciter < sim_tim / T) % 如果当前位置与目标位置的欧几里得距离大于 0.05，且未超过最大时间步，则继续迭代。
   for i = 1:26
    % 参数与变量的更新
    args.p   = [x0;xs]; % set the values of the parameters vector % 设置参数向量的值：当前状态（机器人当前的x,y,θ）和目标状态（期望的x,y,θ）
    args.x0  = [reshape(X0',3*(N+1),1);reshape(u0',2*N,1)]; % initial value of the optimization variables % 优化变量的初始值。包含状态预测 X0 和控制预测 u0。
    % 优化求解
    sol = solver('x0', args.x0, 'lbx', args.lbx, 'ubx', args.ubx,...
        'lbg', args.lbg, 'ubg', args.ubg,'p',args.p); % 使用solver求解优化问题，传入初始值和边界条件。
    % 提取优化结果
    u = reshape(full(sol.x(3*(N+1)+1:end))',2,N)'; % get controls only from the solution % 从优化解中提取控制输入U和状态预测X。
    xx1(:,1:3,mpciter+1)= reshape(full(sol.x(1:3*(N+1)))',3,N+1)'; % get solution TRAJECTORY  % 预测轨迹
    u_cl= [u_cl ; u(1,:)]; % 存储应用的控制输入
   
    t(mpciter+1) = t0; % 在第mpciter+1次迭代中，将当前时间t0记录到时间序列t中。
   
    % Apply the control and shift the solution % 应用控制输入并调整解。
    [t0, x0, u0] = shift(T, t0, x0, u,f); % 应用控制
    xx(:,mpciter+2) = x0; % 更新状态历史,将更新后的状态x0存储到状态历史矩阵 xx 中。
    X0 = reshape(full(sol.x(1:3*(N+1)))',3,N+1)'; % get solution TRAJECTORY % 更新预测状态
    % Shift trajectory to initialize the next step % 移动预测轨迹以初始化下一步。
    X0 = [X0(2:end,:);X0(end,:)]; % 移动预测轨迹窗口
    mpciter
    mpciter = mpciter + 1; % 增加迭代计数
end;
toc % 输出从 tic 到 toc 的代码执行时间。

  % 结束条件与结果绘图
ss_error = norm((x0-xs),2) % 计算最终状态误差。
Draw_MPC_point_stabilization_v1 (t,xx,xx1,u_cl,xs,N,rob_diam) % 调用绘图函数绘制机器人轨迹。
%-----------------------------------------
%-----------------------------------------
%-----------------------------------------
%    Start MHE implementation from here
%-----------------------------------------
%-----------------------------------------
%-----------------------------------------
  % plot the ground truth % 绘制实际轨迹
figure(1)
  % 在第一个子图中绘制机器人 x-方向的实际轨迹。
subplot(311)
plot(t,xx(1,1:end-1),'b','linewidth',1.5); 
axis([0 t(end) 0 1.8]); % 设置 x-轴为时间，y-轴为 x 坐标的范围
hold on
ylabel('x (m)') % 设置 y-轴标签为 x 位置（单位：米）
grid on % 显示网格。
  %在第二个子图中绘制机器人 y-方向的实际轨迹。
subplot(312)
plot(t,xx(2,1:end-1),'b','linewidth',1.5); 
axis([0 t(end) 0 1.8]);
hold on
ylabel('y (m)')
grid on
  %在第三个子图中绘制机器人方向角 θ 的实际轨迹。
subplot(313)
plot(t,xx(3,1:end-1),'b','linewidth',1.5); 
axis([0 t(end) -pi/4 pi/2]); % 设置 θ 的范围为 [−π/4,π/2]。
hold on
xlabel('time (seconds)') % 设置 x-轴标签为时间（单位：秒）。
ylabel('\theta (rad)') % 设置 y-轴标签为方向角 θ（单位：弧度）。
grid on 

% Synthesize the measurments % 合成测量数据
  % 定义测量噪声和控制噪声
con_cov = diag([0.005 deg2rad(2)]).^2; % 控制输入噪声的协方差矩阵，分别对线速度和角速度施加噪声。 % diag([0.005 deg2rad(2)])：对角矩阵，表示控制和测量值的噪声标准差。0.005：线速度噪声标准差。deg2rad(2)：角速度噪声的标准差，角度单位转为弧度。.^2：协方差等于噪声标准差的平方。
meas_cov = diag([0.1 deg2rad(2)]).^2; % 测量值噪声的协方差矩阵，分别对范围和方位角施加噪声。
  %生成模拟的测量值
r = []; % 测量的范围（无噪声）。
alpha = []; % 测量的方位角（无噪声）。
r_noise = []; % 测量的范围（带噪声）。
alpha_noise = []; % 测量的方位角（带噪声）。
for k = 1: length(xx(1,:))-1 % 对于从 1 到 length(xx(1,:))−1 的每个索引 k 进行循环。% xx(1,:) 是机器人的 x-坐标历史，length(xx(1,:)) 表示历史中总的时间步数。k 遍历每个时间步，逐步计算带噪声的测量值。
    % 通过实际轨迹 xx 计算带噪声的测量值 r 和 α，生成一个模拟的测量数据集 y_measurements。为后续状态估计或算法验证提供了噪声模拟输入。
    r = [r; sqrt(xx(1,k)^2+xx(2,k)^2) ];% + sqrt(meas_cov(1,1))*randn(1)];% 计算距离测量值 r % sqrt(xx(1, k)^2 + xx(2, k)^2)：计算机器人当前位置到原点的真实距离。
    alpha = [alpha; atan2(xx(2,k),xx(1,k))];% + sqrt(meas_cov(2,2))*randn(1)];% 计算方位角测量值 alpha % atan2(xx(2, k) , xx(1, k))：计算机器人当前位置相对于原点的真实方位角。
    r_noise = [r_noise; sqrt(xx(1,k)^2+xx(2,k)^2) + sqrt(meas_cov(1,1))*randn(1)];% 计算距离测量值 r % sqrt(xx(1, k)^2 + xx(2, k)^2)：计算机器人当前位置到原点的真实距离。% sqrt(meas_cov(1, 1)) * randn(1)：生成符合测量噪声方差的高斯随机噪声。% meas_cov(1, 1) 是距离测量的方差，通过开平方得到标准差。randn(1) 生成一个标准正态分布的随机数。r = [r; ...]：将当前时间步计算得到的距离测量值添加到 r 中。
    alpha_noise = [alpha_noise; atan2(xx(2,k),xx(1,k))+ sqrt(meas_cov(2,2))*randn(1)];% 计算方位角测量值 alpha % atan2(xx(2, k) , xx(1, k))：计算机器人当前位置相对于原点的真实方位角。sqrt(meas_cov(2, 2)) * randn(1)：生成符合测量噪声方差的高斯随机噪声。% meas_cov(2, 2) 是方位角测量的方差，通过开平方得到标准差。alpha = [alpha; ...]：将当前时间步计算得到的方位角测量值添加到 alpha 中。
end
y_measurements = [ r , alpha ]; % 包含范围和方位角测量值的矩阵。
y_noise = [ r_noise,alpha_noise];% 包含带噪声的范围和方位角测量值的矩阵。
% Plot the cartesian coordinates from the measurements used % 绘制由测量值生成的笛卡尔坐标。
figure(1)
subplot(311)
plot(t,r.*cos(alpha),'r','linewidth',1.5); % 绘制 x-方向的测量值，带噪声的范围和方位角被转换为笛卡尔坐标。% r.*cos(alpha)：范围和方位角转换为 x 坐标。
hold on
grid on
legend('Ground Truth','Measurement')
subplot(312)
plot(t,r.*sin(alpha),'r','linewidth',1.5); % 绘制 y-方向的测量值，带噪声的范围和方位角被转换为笛卡尔坐标。% r.*sin(alpha)：范围和方位角转换为 y 坐标。
hold on
grid on

% plot the ground truth mesurements VS the noisy measurements % 绘制测量值与真实值的对比
figure(2) % 创建新的图形窗口（编号为2）
  %绘制范围 r（真实值和带噪声测量值）的对比图
subplot(211)
plot(t,sqrt(xx(1,1:end-1).^2+xx(2,1:end-1).^2),'b','linewidth',1.5); % 根据真实轨迹 (x,y) 的历史数据计算真实范围：r=(x^2 +y^2)^0.5 % 蓝色线条表示真实范围。
hold on
plot(t,r,'r','linewidth',1.5); % 红色线条表示带噪声的测量范围，来自前面生成的 r。
axis([0 t(end) -0.2 3]); % 设置 x-轴范围为 [0,tend​]，y-轴范围为 [−0.2,3]。
hold on
ylabel('Range: [ r (m) ]') % 设置 y-轴标签为 "Range: [ r (m) ]"，表示范围 r 单位为米。
grid on
legend('Ground Truth','Measurement') % 区分真实值和测量值。
  % 绘制方位角 α（真实值和带噪声测量值）的对比图
subplot(212)
plot(t,atan2(xx(2,1:end-1),xx(1,1:end-1)),'b','linewidth',1.5); % 根据真实轨迹 (x,y) 的历史数据计算真实方位角：α=arctan(x/y) % 蓝色线条表示真实方位角。
hold on
plot(t,alpha,'r','linewidth',1.5); %红色线条表示带噪声的测量方位角，来自前面生成的 α 。
axis([0 t(end) 0.2 1]); % 设置 x-轴范围为 [0,tend​]，y-轴范围为 [0.2,1]。
hold on
ylabel('Bearing: [ \alpha (rad) ]') % 设置 y-轴标签为 "Bearing: [ \alpha (rad) ]"，表示方位角 α 单位为弧度。
grid on

% The following two matrices contain what we know about the system, i.e. % 以下两个矩阵包含了我们对系统已知的信息,即
% the nominal control actions applied (measured) and the range and bearing measurements. % 施加的名义控制动作（测量得到的）以及距离和方位角的测量数据
%-------------------------------------------------------------------------
u_cl; % u_cl 记录了在仿真过程中保存的控制输入历史，表示在系统上实际施加的控制输入。（线速度 v 和角速度 ω）
y_measurements; % 这是生成的不带噪声的测量数据，包含距离 r 和方位角 alpha。
% 保存数据到文件
save('simulated_data.mat','xx', 'u_cl', 'y_measurements','y_noise');

