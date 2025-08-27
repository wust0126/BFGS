
clc
clear all
 % 加载保存的数据
    data1 = load('data1.mat'); % 加载数据文件
    data2 = load('data2.mat'); % 加载数据文件
    data3 = load('data3.mat'); % 加载数据文件
    data4 = load('data4.mat'); % 加载数据文件
    data5 = load('data5.mat'); % 加载数据文件
    data6 = load('data6.mat'); % 加载数据文件
    data7 = load('data7.mat'); % 加载数据文件


    x_temp3 = data4.x_temp3;
    x_temp2 = data3.x_temp2;
    x_temp1 = data5.x_temp1;
    x_temp4 = data7.x_temp4;

    GaussNewtonALADIN_method_time = data3.GaussNewtonALADIN_method_time
    sensitivity_method_time = data5.sensitivity_method_time
    distributedSQP_method_time = data4.distributedSQP_method_time
    QPcasadi_mathod_time = data6.QPcasadi_mathod_time
    BFGSALADIN_method_time = data7.BFGSALADIN_method_time


figure(1)
        semilogy(x_temp2, 'LineWidth', 2)
        xlabel('k','FontName', 'Times New Roman', 'FontSize', 12)
        ylabel('$\sum^N_{i=1}\|Y_{i}^{k} - Y_{i}^*\|_\infty$','Interpreter', 'latex','FontName', 'Times New Roman', 'FontSize', 12)
        grid on;
        hold on;
        semilogy(x_temp1,'g', 'LineWidth', 2)
        grid on;
        hold on;
        semilogy(x_temp3,'k--', 'LineWidth', 2)
        %legend('Efficient Gauss-Newton ALADIN','Efficient Sensitivity Assisted ALADIN','Efficient Distributed SQP','FontName', 'Times New Roman', 'FontSize', 12);
        grid on;
        hold on;
        semilogy(x_temp4,'b', 'LineWidth', 2)
        labels = { ...
    '{\fontname{SimSun}高效高斯-牛顿}{\fontname{Times New Roman} ALADIN}', ...
    '{\fontname{SimSun}高效敏感性辅助}{\fontname{Times New Roman} ALADIN}', ...
    '{\fontname{SimSun}高效分布式}{\fontname{Times New Roman} SQP}', ...
    '{\fontname{SimSun}高效}{\fontname{Times New Roman} ALADIN-BFGS}' ...
    };

legend(labels, 'Interpreter','tex', 'FontSize',12);
