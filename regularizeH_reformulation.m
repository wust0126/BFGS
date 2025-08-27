% Eigenvalue modification of the Hessian in case of negative curvature 
% (cf. chapter 6.3 of Nocedal and Wright)Hessian Modification
% Hessian的特征值修正，用于处理负曲率问题（参考Nocedal和Wright的第6.3章）

function [ Hreg ] = regularizeH_reformulation( H )
    % eigenvalue decomposition of the hessian
    % 对Hessian矩阵进行特征值分解
    [V,D] = eig(full(H));
    
    % Extract the eigenvalues from the diagonal matrix D
    % 从对角矩阵D中提取特征值，存放在向量e中
    e = diag(D);
            
    % alternative approach: add smallest eigenvalue
    % 另一种方法：在特征值上加上常数，确保最小特征值为正
    % e = e + max(0,-min(e)) + 1e-6; 
    % didReg = false;
    % if min(e) < 0
    %    didReg = true; 
    % end
            
    % flip the eigenvalues 
    % 将特征值取绝对值（即把负特征值变为正特征值）
    e = abs(e);
    
    % e(e>=1e6) = 1e7;
    % （可选）对过大的特征值进行饱和处理，此行被注释掉
 
    % modify zero and too large eigenvalues (regularization)
    % 修改过小或过大的特征值以进行正则化处理
    reg = 1e-4;
    % 设置正则化阈值为1e-4
    e(e<=reg) = 1e1; % 1e-4
    % 对于小于等于阈值的特征值，将其设定为1e1（10），以防步长过小
    
    % e(e>=1e6) = 1e6;
    % （可选）对过大的特征值进行限制
          
    % Regularization for small stepsize
    % 根据修改后的特征值重构Hessian矩阵，实现步长正则化
    Hreg = real(V * diag(e) * V');
    % 利用特征向量矩阵V和修改后的特征值对角矩阵重构Hessian，并取实部输出

end
