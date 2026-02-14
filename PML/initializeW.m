function W_init = initializeW(samples, anchors, F, L, lambda)

    [~, dim_fea] = size(samples);
    W_init = (samples' * samples + anchors' * anchors + lambda .* eye(dim_fea)) \ (samples' * F + anchors' * L);

end
