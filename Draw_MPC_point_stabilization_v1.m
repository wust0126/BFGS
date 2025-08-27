function Draw_MPC_point_stabilization_v1(t,xx,xx1,u_cl,xs,N,rob_diam) %  函数 Draw_MPC_point_stabilization_v1 用于绘制基于模型预测控制（MPC）的点稳定过程
  % t: 时间数组，用于描述每个时间步的时间点。
  % xx: 机器人位置的实际轨迹数据（状态矩阵），维度为 nx × k × m，表示不同时间步 k 下各状态。
  % xx1: 机器人未来的预测轨迹（由MPC预测得到的轨迹），维度为 N × 2 × k。
  % u_cl: 控制输入历史数据，用于绘制控制输入的变化。
  % xs: 目标位置（或者参考位置），是一个数组 [x, y, theta]。
  % N: 预测地平线的长度（未来的时间步数）。
  % rob_diam: 机器人的直径，用于可视化绘制机器人轮廓。

% 绘图设置
set(0,'DefaultAxesFontName', 'Times New Roman') % 设置默认的绘图字体为 "Times New Roman"。
set(0,'DefaultAxesFontSize', 12) % 设置默认字体大小为 12
  % set(0, ...) 是 MATLAB 的全局设置，用于调整所有图形对象的属性。这样，所有生成的图形都会使用相同的设置。

line_width = 1.5; %  定义线条宽度为 1.5
fontsize_labels = 14; %  定义标签的字体大小为 14

%--------------------------------------------------------------------------
%-----------------------Simulate robots -----------------------------------
%--------------------------------------------------------------------------

% 初始化变量，初始化用于存储机器人的历史轨迹的数组
x_r_1 = []; % 初始化一个空数组 x_r_1
y_r_1 = []; % 初始化一个空数组 y_r_1

% 绘制机器人圆的相关参数，生成一个圆的轮廓，用于绘制障碍物的边界
r = rob_diam/2;  % obstacle radius % 障碍物的半径，rob_diam是障碍物的直径
ang=0:0.005:2*pi;  % 定义角度范围，从0到2*pi，步长为0.005
xp=r*cos(ang); % 计算以半径r为半径的圆在x轴上的投影坐标
yp=r*sin(ang); % 计算以半径r为半径的圆在y轴上的投影坐标

%绘图设置和动画窗口
figure(500) % 创建编号为500的图形窗口，如果该窗口存在则激活它
% Animate the robot motion %这段代码用于动画显示机器人运动
%figure;%('Position',[200 200 1280 720]); % 创建一个图形窗口，并设定其大小和位置 ([200 200 1280 720] 表示图形窗口的起始位置和尺寸)。
set(gcf,'PaperPositionMode','auto')  % 设置当前图形的打印位置模式为自动，这样打印时保持屏幕上的比例
set(gcf, 'Color', 'w');  % 设置当前图形窗口的背景颜色为白色 ('w' 表示 white)
set(gcf,'Units','normalized','OuterPosition',[0 0 0.55 1]); % 设置当前图形窗口的单位为归一化比例，并且指定其外部位置，占据屏幕的 55% 宽度和 100% 高度

% 动画循环
tic  % 开始计时
for k = 1:size(xx,2) % 循环遍历 k 从 1 到 xx 的列数，用于生成动画
    h_t = 0.14; w_t=0.09; % triangle parameters % 三角形参数，高度 h_t 和宽度 w_t ,这个三角形表示机器人
    
    % 参考状态的坐标和角度
    x1 = xs(1); y1 = xs(2); th1 = xs(3);
    x1_tri = [ x1+h_t*cos(th1), x1+(w_t/2)*cos((pi/2)-th1), x1-(w_t/2)*cos((pi/2)-th1)];%,x1+(h_t/3)*cos(th1)];
    y1_tri = [ y1+h_t*sin(th1), y1-(w_t/2)*sin((pi/2)-th1), y1+(w_t/2)*sin((pi/2)-th1)];%,y1+(h_t/3)*sin(th1)];
    fill(x1_tri, y1_tri, 'g'); % plot reference state % 用绿色绘制参考状态的三角形
    hold on; % 保持图形，以便后续继续绘制

    % 实际状态的坐标和角度
    x1 = xx(1,k,1); y1 = xx(2,k,1); th1 = xx(3,k,1);
    x_r_1 = [x_r_1 x1]; % 记录机器人轨迹的 x 坐标
    y_r_1 = [y_r_1 y1]; % 记录机器人轨迹的 y 坐标
    x1_tri = [ x1+h_t*cos(th1), x1+(w_t/2)*cos((pi/2)-th1), x1-(w_t/2)*cos((pi/2)-th1)];%,x1+(h_t/3)*cos(th1)];
    y1_tri = [ y1+h_t*sin(th1), y1-(w_t/2)*sin((pi/2)-th1), y1+(w_t/2)*sin((pi/2)-th1)];%,y1+(h_t/3)*sin(th1)];
       % 这段代码用于定义机器人表示三角形的三个顶点的坐标 (x1_tri 和 y1_tri)，并通过机器人的当前位置 (x1, y1) 和方向角 th1 来计算三角形的每个顶点。x1_tri 和 y1_tri 分别是三角形三个顶点的 x 和 y 坐标。
       % 第一个顶点：x1 + h_t * cos(th1) 和 y1 + h_t * sin(th1) 代表三角形的尖端，这个点位于机器人朝向的方向上，距离为 h_t。
       % 第二个顶点：x1 + (w_t / 2) * cos((pi / 2) - th1) 和 y1 - (w_t / 2) * sin((pi / 2) - th1) 代表三角形的左下角。这里利用 (pi / 2) - th1 来计算角度，使得顶点在与当前方向垂直的方向上，偏移为三角形宽度的一半。
       % 第三个顶点：x1 - (w_t / 2) * cos((pi / 2) - th1) 和 y1 + (w_t / 2) * sin((pi / 2) - th1) 代表三角形的右下角，计算方式类似于第二个顶点，只是方向相反。
    plot(x_r_1,y_r_1,'-r','linewidth',line_width);hold on % plot exhibited trajectory  % 绘制已经执行的轨迹，用红色实线
    if k < size(xx,2) % plot prediction  % 如果还未到最后一帧，则绘制预测轨迹
        plot(xx1(1:N,1,k),xx1(1:N,2,k),'r--*') % 绘制预测轨迹，用红色虚线和星号
    end
    
    fill(x1_tri, y1_tri, 'r'); % plot robot position % 用红色绘制机器人当前位置的三角形
    plot(x1+xp,y1+yp,'--r'); % plot robot circle % 绘制代表机器人的圆形轮廓，用红色虚线
    
    hold off % 释放图形，结束本次绘制
    %figure(500) % 注释掉的代码，可能用于设置特定的窗口

    % 添加坐标轴标签
    ylabel('$y$-position (m)','interpreter','latex','FontSize',fontsize_labels) % $y$-position (m) 和 $x$-position (m) 表示坐标轴的名称。
    xlabel('$x$-position (m)','interpreter','latex','FontSize',fontsize_labels) % 'interpreter', 'latex' 表示标签中使用 LaTeX 格式进行显示。% 'FontSize', fontsize_labels 设置标签的字体大小
    axis([-0.2 1.8 -0.2 1.8]) % 设置坐标轴的范围
    pause(0.0) % 暂停，控制动画的速度
    box on; % 打开坐标轴边框
    grid on  % 打开网格
    %aviobj = addframe(aviobj,gcf);  % 注释掉的视频生成代码，用于保存每一帧
    drawnow % 强制立即更新图形
    % for video generation % 保存当前帧用于视频生成
    F(k) = getframe(gcf); % to get the current frame % 获取当前窗口的帧并保存到 F 中
end
toc % 停止计时，显示执行时间
close(gcf) % 关闭当前图形窗口
%viobj = close(aviobj) % 注释掉的代码，关闭视频对象
%video = VideoWriter('exp.avi','Uncompressed AVI'); % 注释掉的视频生成代码，保存为未压缩 AVI 格式

% video = VideoWriter('exp.avi','Motion JPEG AVI');% 注释掉的视频生成代码，保存为 Motion JPEG AVI 格式
% video.FrameRate = 5;   % 设置帧率为每秒 5 帧（取决于采样时间和帧数）
% (frames per second) this number depends on the sampling time and the number of frames you have
% open(video) % 打开视频文件以进行写入
% writeVideo(video,F)  % 写入保存的帧 F
% close (video) % 关闭视频文件

% 控制输入绘图
figure % 创建一个新的图形窗口
subplot(211) % 创建一个 2 行 1 列的子图，并激活第一个子图
stairs(t,u_cl(:,1),'k','linewidth',1.5);% 用阶梯图绘制控制信号 u_cl 的第 1 列，颜色为黑色，线宽为 1.5
axis([0 t(end) -0.35 0.75]) % 设置 x 轴和 y 轴的范围 
ylabel('v (rad/s)') % 设置 y 轴标签，表示速度 v 的单位为弧度每秒 (rad/s)
grid on % 打开网格线

subplot(212) % 创建并激活第 2 个子图（在第一个子图的下方）
stairs(t,u_cl(:,2),'r','linewidth',1.5); % 用阶梯图绘制控制信号 u_cl 的第 2 列，颜色为红色，线宽为 1.5
axis([0 t(end) -0.85 0.85]) % 设置 x 轴和 y 轴的范围
xlabel('time (seconds)')  % 设置 x 轴标签，表示时间，单位为秒
ylabel('\omega (rad/s)') % 设置 y 轴标签，表示角速度 \omega 的单位为弧度每秒 (rad/s)
grid on % 打开网格线