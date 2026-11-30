function [best,history] = boundedICOA(f,center,opt,stream)
% Equations (30)-(41), with box bounds around the supplied initial estimate.
N = opt.Population;
T = opt.Iterations;
d = numel(center);
lo = center-opt.Radius; hi = center+opt.Radius;
pop = lo+(hi-lo).*rand(stream,N,d);
pop(1,:) = center;
scores = zeros(N,1);
for i = 1:N, scores(i) = f(pop(i,:)); end
[bestScore,idx] = min(scores);
best = pop(idx,:);
history = zeros(T+1,1);
history(1) = f(center);
for t = 1:T
    [~,idx] = min(scores);
    cave = (best+pop(idx,:))/2;
    temp = 15+20*rand(stream);
    rate = 0.2*exp(-0.5*((temp-25)/3)^2)/(sqrt(2*pi)*3);
    greedy = rand(stream) <= 1-(expm1(t/T)/expm1(1))^5;
    previous = pop;
    for i = 1:N
        x = previous(i,:);
        if temp > 30
            if rand(stream) <= 0.5
                y = x+(2-t/T)*rand(stream,1,d).*(cave-x);
            else
                rival = 1+round(rand(stream)*(N-1));
                y = x-previous(rival,:)+cave;
            end
        elseif temp > 20
            Q = 3*rand(stream)*scores(i)/max(bestScore,eps);
            if Q > 2
                y = x+exp(-1/Q)*best*rate.*(cos(2*pi*rand(stream,1,d))-sin(2*pi*rand(stream,1,d)));
            else
                y = (x-best)*rate+rate*rand(stream,1,d).*x;
            end
        else
            l = 2*rand(stream,1,d)-1;
            y = best+abs(best-x).*exp(l).*cos(2*pi*l);
        end
        y = min(hi,max(lo,y));
        cost = f(y);
        if ~greedy || cost < scores(i)
            pop(i,:) = y;
            scores(i) = cost;
        end
    end
    [generationBest,idx] = min(scores);
    if generationBest < bestScore
        best = pop(idx,:);
        bestScore = generationBest;
    end
    history(t+1) = bestScore;
end
end
