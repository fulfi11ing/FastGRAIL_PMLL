function L = estimating_label_correlation_matrix(Y_P)
    num_class = size(Y_P, 2);
    n = size(Y_P, 1);

    R = zeros(num_class, num_class);
    for i = 1:num_class
        for j = 1:num_class
            if i == j
                R(i, j) = 0;
            else
                if sum(Y_P(:, i)) == 0 && sum(Y_P(:, j)) == 0
                    R(i, j) = 1e-5;  % avoid divide zero error
                else
                    R(i, j) = (Y_P(:, i)' * Y_P(:, j)) / (sum(Y_P(:, i)) + sum(Y_P(:, j)));
                end
            end
        end
    end

    D_1_2 = diag(1 ./ sqrt(sum(R, 2)));
    L = D_1_2 * R * D_1_2;
    L = nan_to_num(L);

    function L = nan_to_num(L)
        L(isnan(L)) = 0;
    end
end