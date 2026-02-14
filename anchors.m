function [C,midx]=anchors(train_samples,  num_clustering, normalized)
    
    if strcmp(normalized, 'z_score')
        train_data = zscore(train_samples);
        %disp("Normalization has been completed!!!")
    else
        train_data = train_samples; 
        %disp("Normalization is not employed!!!")
    end
    [~,C,~,~,midx,~] = kmedoids(train_data, num_clustering);

end