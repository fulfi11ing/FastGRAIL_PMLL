function [HammingLoss,RankingLoss,OneError,Coverage,Average_Precision,Pre_Labels] = PML_test( test_data,test_target,W)



threshold=0.85;
predict_values=test_data*W;
[num_testing,num_class] = size(test_target);
outputValue=predict_values;
for i=1:num_testing
    outputValue(i,:)=(outputValue(i,:)-min(min(outputValue(i,:))))/(max(max(outputValue(i,:)))-min(min(outputValue(i,:))));
end
Outputs=outputValue';
Pre_Labels=zeros(num_class,num_testing);
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
for i=1:num_testing
    for j=1:num_class
        if(Outputs(j,i)>threshold)
            Pre_Labels(j,i)=1;
        else
            Pre_Labels(j,i)=0;
        end
    end
end
HammingLoss=Hamming_loss(Pre_Labels,test_target');
RankingLoss=Ranking_loss(Outputs,test_target');
OneError=One_error(Outputs,test_target');
Coverage=coverage(Outputs,test_target');
Average_Precision=Average_precision(Outputs,test_target');
%disp(Outputs(:,1:5));te = test_target';disp(te(:,1:5));
end

