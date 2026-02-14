function W_step = updateW(samples, F, W, rho,  epsilon)
    [~, num_samples] = size(samples);
    W_step = (samples' * samples + rho.* eye(num_samples)) \ (samples' * F);
end