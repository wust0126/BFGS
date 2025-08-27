% first casadi test for mpc fpr mobile robots
% 清理工作空间、关闭所有图形窗口并清屏。确保之前的变量、图形和输出不会干扰当前代码执行。

import casadi.*

% Let's now formulate our MHE problem
%------------------------------------
  % MHE问题的设置
T = 0.2; %[s] % T=0.2 秒，表示采样时间
N_MHE = 25; % Estimation horizon % 估计的时间窗口长度
n_states = 3; % 状态维度 (x, y, theta)
n_controls = 2; % 控制维度 (v, omega)

 % 加载保存的数据
data = load('simulated_data.mat'); % 加载数据文件
u_cl = data.u_cl; % 提取控制输入
y_measurements_data = data.y_measurements; % 提取测量数据（无噪声）
y_noise_data = data.y_noise; % 提取测量数据（有噪声）

  % 状态与控制输入的定义
% v_max = 0.6; v_min = -v_max; % 定义速度 v 和角速度 ω 的上下界。
% omega_max = pi/4; omega_min = -omega_max; % 和控制变量 v,ω。
x = SX.sym('x'); y = SX.sym('y'); theta = SX.sym('theta'); % 定义状态变量 x,y,θ 
states = [x;y;theta]; n_states = length(states); % 组合为状态向量

 v = SX.sym('v'); omega = SX.sym('omega'); % 定义控制变量 v,ω。
 controls = [v;omega]; n_controls = length(controls); % 组合为控制向量


  % 定义系统动力学模型
rhs = [v*cos(theta);v*sin(theta);omega]; % system r.h.s % 系统的右端动力学模型的状态转移方程。
f = Function('f',{states,controls},{rhs}); % MOTION MODEL %动力学模型

  % 定义测量变量
r = SX.sym('r'); alpha = SX.sym('alpha'); % range and bearing % 定义测量值 r（范围）和 α（方位角）
measurement_rhs = [sqrt(x^2+y^2+1e-8); atan2(y, x)]; % 定义测量模型的输出方程，用于计算测量值 r 和 α
h = Function('h',{states},{measurement_rhs}); % MEASUREMENT MODEL % 定义测量模型 h(x)，将状态变量映射到测量值
% y_tilde = [r;alpha]; % y tilde表示带噪声的实际测量值，用于和 h(x) 的输出对比，计算测量误差。

  % Decision variables % 定义决策变量
% U = SX.sym('U',n_controls,N_MHE);    %(controls) % U：控制变量矩阵，大小为 ncontrols×NMHE。包括预测窗口内的控制输入（线速度 v 和角速度 ω）。
X = SX.sym('X',n_states,(N_MHE+1));  %(states) [remember multiple shooting] % X：状态变量矩阵，大小为 nstates×(NMHE+1)。

  % 参数变量（初始状态估计值、测量值、控制输入）
x_init = [0.1; 0.1; 0.0]; % 初始状态估计值
y_measurements = SX.sym('y_measurements', 2, N_MHE + 1); % 测量值 (范围和方位角)
u_controls = SX.sym('u_controls', n_controls, N_MHE); % 控制输入 (速度和角速度)


  % 定义参数 
P = SX.sym('P', 2 , (N_MHE + 1) + N_MHE); % 定义参数矩阵 P，大小为 2×(NMHE+NMHE+1) % parameters (include r and alpha measurements as well as controls measurements) % 包括范围 r、方位角 α 的测量值，以及控制输入。

P_init = diag([1, 1, 0.1]); % 初始状态权重矩阵
V = diag([0.1, deg2rad(2)]); % 测量误差协方差矩阵的逆
% V = sqrt(meas_cov); % weighing matrices (output)  y_tilde - y % 定义测量误差的加权矩阵 V 和控制误差的加权矩阵 W % meas_cov 是测量噪声协方差矩阵
% W = inv(sqrt(con_cov)); % weighing matrices (input)   u_tilde - u % con_cov 是控制噪声协方差矩阵。
 
  % 初始化目标函数和约束向量
obj = 0; % Objective function % obj 是优化问题的目标函数，表示测量误差和控制误差的总和
g = [];  % constraints vector % g 是约束条件向量，用于确保状态和控制输入满足动力学模型。

  % 初始状态偏差加权
obj = obj + 0.5 * (X(:,1) - x_init)' * inv(P_init) * (X(:,1) - x_init);
           % X(:,1)：表示第一个时间步的状态向量（即优化问题中的初始状态），包含 x,y,θ。
           % x_init：表示对初始状态的先验估计值，即外部传入的已知初始状态。

  % 构建测量误差的目标函数
for k = 1:N_MHE+1 % 遍历所有时间步，计算测量误差并累加到目标函数中
    st = X(:,k); % 状态 st：X(:,k) 是当前时间步的状态 [x,y,θ]。
    h_x = h(st); % 测量模型输出 hx：通过测量模型 h(st) 计算当前状态对应的范围 r 和方位角 α。
    y_tilde = P(:,k); % 测量值 ytilde：P(:,k) 是测量的 r 和 α。
    obj = obj+ 0.5 * (y_tilde-h_x)' * inv(V) * (y_tilde-h_x); % calculate obj % 测量误差的加权和：obj ,对测量误差进行加权并累加到目标函数中
end

  % 构建控制误差的目标函数
% for k = 1:N_MHE % 遍历每个时间步，计算控制误差并将其加权累加到目标函数中
%    con = U(:,k); % 当前控制输入 con：U(:,k) 是当前时间步的优化控制变量 [v,ω]
%    u_tilde = P(:,N_MHE+ k); % 名义控制输入 u_tilde：P(:,NMHE+k) 是参数中记录的名义控制输入（可能带噪声）
%    obj = obj+ (u_tilde-con)' * W * (u_tilde-con); % calculate obj % 控制误差的加权和：obj 对控制误差进行加权并累加到目标函数中
% end

  % multiple shooting constraints % 添加多重射击约束
for k = 1:N_MHE % 遍历每个时间步，添加多重射击法的动态约束 
    st = X(:,k);  % 当前状态 st：X(:,k) 是当前时间步的状态 [x,y,θ]
    con = P(:,(N_MHE+1)+k);  % 当前控制输入 con：从参数矩阵 P 提取控制输入 [v,ω] 
    st_next = X(:,k+1); % 下一状态 st_next：X(:,k+1) 是下一时间步的状态变量。
    f_value = f(st,con); % 使用动力学模型计算状态变化
    st_next_euler = st+ (T*f_value);  % 使用欧拉积分计算下一状态
    g = [g;st_next-st_next_euler]; % compute constraints % 动态约束
end


  % make the decision variable one column  vector % 将决策变量转换为列向量
OPT_variables = [reshape(X,n_states*(N_MHE+1),1)];
 
tic;  % 记录时间
  % 定义非线性规划问题
nlp_mhe = struct('f', obj, 'x', OPT_variables, 'g', g, 'p', P);
 
  % 配置求解器选项
opts = struct;
% opts.ipopt.max_iter = 2000; % 最大迭代次数设置为 2000
% opts.ipopt.print_level =0;%0,3 % 禁止打印详细求解过程
% opts.print_time = 0; % 是否显示运行时间
% opts.ipopt.acceptable_tol =1e-8; % 可接受的容忍度
% opts.ipopt.acceptable_obj_change_tol = 1e-6; % 可接受的目标函数变化容忍度

  %  创建求解器对象
solver = nlpsol('solver', 'ipopt', nlp_mhe,opts);

  % 初始化约束和变量边界
args = struct;
args.lbg(1:n_states*(N_MHE)) = 0; % equality constraints % 动力学约束的下界
args.ubg(1:n_states*(N_MHE)) = 0; % equality constraints  % 动力学约束的上界

  % 设置状态变量的边界
% args.lbx(1:3:3*(N_MHE+1),1) = -2; %state x lower bound % x 的下界
% args.ubx(1:3:3*(N_MHE+1),1) = 2; %state x upper bound  % x 的上界
% args.lbx(2:3:3*(N_MHE+1),1) = -2; %state y lower bound % y 的下界
% args.ubx(2:3:3*(N_MHE+1),1) = 2; %state y upper bound  % y 的上界
% args.lbx(3:3:3*(N_MHE+1),1) = -pi/2; %state theta lower bound  % θ 的下界
% args.ubx(3:3:3*(N_MHE+1),1) = pi/2; %state theta upper bound  % θ 的上界

  % 设置控制变量的边界
% args.lbx(3*(N_MHE+1)+1:2:3*(N_MHE+1)+2*N_MHE,1) = v_min; %v lower bound % v 的下界
% args.ubx(3*(N_MHE+1)+1:2:3*(N_MHE+1)+2*N_MHE,1) = v_max; %v upper bound % v 的上界
% args.lbx(3*(N_MHE+1)+2:2:3*(N_MHE+1)+2*N_MHE,1) = omega_min; %omega lower bound % ω 的下界
% args.ubx(3*(N_MHE+1)+2:2:3*(N_MHE+1)+2*N_MHE,1) = omega_max; %omega upper bound  % ω 的上界
%----------------------------------------------
% ALL OF THE ABOVE IS JUST A PROBLEM SET UP 以上所有代码都是在为移动窗口估计（MHE）问题进行问题设置。

% MHE Simulation  MHE 仿真
%------------------------------------------
t = (0:N_MHE) * T; % 时间向量
  % 初始化控制和状态变量
U0 = zeros(N_MHE,2);   % two control inputs for each robot % U0 ：预测窗口内的控制输入序列 [v,ω]，初始值为零
X0 = zeros(N_MHE+1,3); % initialization of the states decision variables % X0 ：预测窗口内的状态序列 [x,y,θ]，初始值为零

  % 使用测量值初始化控制和状态
U0 = u_cl(1:N_MHE,:); % initialize the control actions by the measured % 通过已测量的控制输入初始化控制变量
% y_measurements_trans=transpose(y_measurements_data);
X0(:,1:2) = [y_noise_data(1:N_MHE+1,1).*cos(y_noise_data(1:N_MHE+1,2)),y_noise_data(1:N_MHE+1,1).*sin(y_noise_data(1:N_MHE+1,2))]; % initialize the states from the measured range and bearing % 通过测量的范围和方位角初始化状态变量

 % 设置优化参数
k=1; % 起始时间步
% Get the measurements window and put it as parameters in p % 获取测量值窗口，并将其作为参数传递给优化问题中的参数 P
args.p   = [y_noise_data(k:k+N_MHE,:)',u_cl(k:k+N_MHE-1,:)']; % 设置优化问题的参数 args.p：包括测量值 r,α 和控制输入 [v,ω]。

  % initial value of the optimization variables % 设置优化变量的初始值并求解优化问题
args.x0  = [reshape(X0',3*(N_MHE+1),1)]; % 将状态和控制变量初始值展平为列向量，赋值给args.x0
sol = solver('x0', args.x0, 'lbg', args.lbg, 'ubg', args.ubg,'p',args.p); % 求解器返回优化解sol，包括最优的状态序列和控制序列

  % 提取求解结果
% U_sol = reshape(full(sol.x(n_states*(N_MHE+1)+1:end))',n_controls,N_MHE)'; % get controls only from the solution % 控制序列
X_sol = reshape(full(sol.x(1:n_states*(N_MHE+1)))',n_states,N_MHE+1)'; % get solution TRAJECTORY % 状态轨迹
toc

% 假设y_noise数据已载入，其中第一列是r，第二列是alpha
% r_noise = y_noise(:,1);     % 距离测量值
% alpha_noise = y_noise(:,2); % 方位角测量值

% 转换为笛卡尔坐标
% x_meas = r_noise .* cos(alpha); % 将极坐标转换为x坐标
% y_meas = r_noise .* sin(alpha); % 将极坐标转换为y坐标

  % 绘制结果
figure(1)
subplot(311) % 绘制 x-坐标轨迹。
plot(t, y_noise_data(:,1).* cos( y_noise_data(:,2)), 'r', 'linewidth', 1.5); hold on
plot(t,X_sol(:,1),'g','linewidth',1.5); hold on
axis([0 t(end) 0 1.8]); % 设置 x-轴为时间，y-轴为 x 坐标的范围
hold on
xlabel('time(s)');
ylabel('x(m)');
grid on
legend('Measurement','MHE')

subplot(312) % 绘制 y-坐标轨迹
plot(t, y_noise_data(:,1).* sin( y_noise_data(:,2)), 'r', 'linewidth', 1.5); hold on
plot(t,X_sol(:,2),'g','linewidth',1.5); hold on
axis([0 t(end) 0 1.8]); % 设置 x-轴为时间，y-轴为 x 坐标的范围
hold on
xlabel('time(s)');
ylabel('y(m)');
grid on
legend('Measurement','MHE')

subplot(313) % 绘制方向角 θ-坐标轨迹
% plot(t, y_noise_data(:,2), 'r', 'linewidth', 1.5); hold on
plot(t,X_sol(:,3),'g','linewidth',1.5); hold on
axis([0 t(end) -pi/4 pi/2]); % 设置 θ 的范围为 [−π/4,π/2]。
hold on
xlabel('time(s)');
ylabel('\theta(rad)');
% 绿色线条：表示 MHE 优化得到的轨迹，与测量值对比
grid on
save('data1.mat','X_sol');