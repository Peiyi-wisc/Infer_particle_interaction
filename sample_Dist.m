function samples = sample_Dist(pdf_func, n)
% Generate samples using acceptance-rejection

    samples = zeros(n, 1);
    count = 0;
    x_min = -5; x_max = 5;
    M = 1;  
    
    while count < n
        x = x_min + (x_max - x_min) * rand();
        u = rand();
        
        if u <= pdf_func(x) / M
            count = count + 1;
            samples(count) = x;
        end
    end
end