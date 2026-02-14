function G_step = updateG(F,L_1,B,epsilon, miu_1, eta)

    [num,~] = size(L_1);
    G_step = (miu_1*F-B) / (2*eta*(eye(num)-L_1)+miu_1*eye(num) + epsilon);

end