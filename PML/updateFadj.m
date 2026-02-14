function F_score_full = updateFadj(samples, train_p_target, S, F, L, W, G, A, miu, gamma, epsilon, lambda)
    
    [num_samples, ~] = size(samples);
    S_hat = diag(sum(S,2));%G

    F_score_full = ((lambda+miu/2+1)*eye(num_samples) + gamma .* S_hat) \ (samples * W + gamma .* (S * L) + lambda*train_p_target + miu/2*G+A/2);
    F_score_full = F_score_full.*train_p_target;
    F_score_full(isnan(F_score_full)) = 0;
    F_score_full = normalize(F_score_full, 'range');
end

