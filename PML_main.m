function [W_current] = PML_main(train_samples, train_p_target,train_target, train_anchors, test_samples, test_target, gamma, eta, lambda,rho, k, epsilon, maxIter,idx)
    sigma = 1.1;
    miu_1 = 0;
    [~,m]=size(train_samples);[~,q] = size(train_p_target);
    F_init = initializeF(train_p_target);
    L_init = initializeL(F_init,idx);
    W_init = zeros(m, q)+epsilon;
    L_1 = estimating_label_correlation_matrix(train_p_target);
    G_current = zeros(size(F_init));
    F_current = F_init;
    W_current = W_init;
    L_current = L_init;
    B = zeros(size(F_init));
    for i = 1 : maxIter

        % update S
        S_current = updateS(train_samples, train_anchors, F_current, L_current, gamma, k);
        % update F
        F_step = updateFadj(train_samples, train_p_target, S_current, F_current ,L_current, W_current,G_current,B,miu_1, gamma, epsilon,lambda);
        % update G
        G_step = updateG(F_current,L_1,B, epsilon, miu_1, eta);
        % update U
        W_step = updateW(train_samples,  F_current,  W_current, rho,  epsilon);
        W_current = W_step;
        F_current = F_step;
        G_current = G_step;
        B = updateB(B,miu_1,F_current,G_current);
        miu_1 = min(10,sigma*miu_1);%miu_max
        
    end

end
    