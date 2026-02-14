function S_step = updateS(samples, anchors, F, L, gamma, k)

    DxStA = pdist2(samples, anchors);
    DfStA = pdist2(F, L);
    DStA =  DxStA + gamma .* DfStA;
    [sorted_DStA, idx_sorted_DStA] = sort(DStA, 2);
    knn_DStA = sorted_DStA(:, 1:k);

    knn_dist = zeros(size(DStA)); 
    knn_idx_DStA = idx_sorted_DStA(:, 1:k);
    knn_dist = replaceElements(knn_dist, DStA, knn_idx_DStA);

    eta_vector = max(knn_DStA, [], 2);

    q = knn_dist ./ eta_vector;
    S_step = zeros(size(DStA));
    S_step = replaceElements(S_step, exp(-q), knn_idx_DStA);
    
    D_1 = diag(1 ./ sqrt(sum(S_step, 1)));
    D_2 = diag(1 ./ sqrt(sum(S_step, 2)));
    S_1 = D_2 * S_step * D_1;
    S_1(isnan(S_1)) = 0;
    S_step = S_1 ./ sum(S_1, 2);
end
