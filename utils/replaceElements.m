function results = replaceElements(A, B, idx)
    num_rows = size(A, 1);
    num_cols = size(A, 2);

    row_indices = repmat((1 : num_rows)', 1, size(idx, 2));      
    
    linear_indices = sub2ind([num_rows, num_cols], row_indices, idx);

    results = A;

    results(linear_indices) = B(linear_indices);
end
