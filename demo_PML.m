clear all;clc;
rng(698);

data = 'emotions r=1.mat';

num_folds = 5;
k=10;

gamma = 1;
eta = 0.1;
lambda = 1;
rho = 100;
epsilon = 1e-6;
maxIter = 50;
load(data);
[n_sample,~]= size(data);
I = 1:n_sample;
n_test = round(n_sample/num_folds);
fold_times = zeros(1, num_folds);
result=zeros(num_folds,5);
for i = 1 : num_folds
    start_ind = (i-1)*n_test + 1;
    if i==num_folds
        test_ind = start_ind:n_sample;
    else
        test_ind = start_ind:start_ind+n_test-1;
    end
    train_ind = setdiff(I,test_ind);
   
    train_data_k = data(train_ind, :);
    train_p_target = partial_labels(:,train_ind)';test_p_target = partial_labels(:, test_ind)';
    test_data = data(test_ind,:);test_target = target(:, test_ind)';train_target = target(:, train_ind)';
    train_p_target(train_p_target==-1)=0; 
    test_target(test_target==-1)=0;

    [train_data_k, settings]=mapminmax(train_data_k');
    test_data=mapminmax('apply',test_data',settings);
    train_data_k(find(isnan(train_data_k)))=0;
    test_data(find(isnan(test_data)))=0;
    train_data_k=train_data_k';
    test_data=test_data';
    tic;

    [~,num_clustering_num] = size(train_ind);
    num_clustering = floor(sqrt(num_clustering_num/2));
    [train_anchors,idx] = anchors(train_data_k,  num_clustering, 0);
    k = min(k,num_clustering);


    [W] = PML_main(train_data_k, train_p_target,train_target, train_anchors, test_data, test_target, gamma, eta, lambda,rho,k, epsilon, maxIter,idx);
    [HammingLoss,RankingLoss,OneError,Coverage,Average_Precision,Outputs] = PML_test( test_data,test_target,W);
    result(i,:) = [HammingLoss,RankingLoss,OneError,Coverage,Average_Precision];
    elapsedTime = toc; 
    fold_times(i) = toc;
end

HammingLoss=result(:,1);
RankingLoss=result(:,2);
OneError=result(:,3);
Coverage=result(:,4);
Average_Precision=result(:,5);

fprintf('HammingLoss: %.3f %.3f\nRankingLoss: %.3f %.3f\nOneError: %.3f %.3f\nCoverage: %.3f  %.3f\nAverage_Precision: %.4f %.3f\n',mean(HammingLoss),std(HammingLoss),mean(RankingLoss),std(RankingLoss),mean(OneError),std(OneError),mean(Coverage),std(Coverage),mean(Average_Precision),std(Average_Precision));

