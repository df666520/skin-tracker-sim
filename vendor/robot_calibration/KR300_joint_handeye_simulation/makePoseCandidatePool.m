function qControllerDeg = makePoseCandidatePool(numCandidates, rangeDeg)
%MAKEPOSECANDIDATEPOOL Generate controller-angle candidates in degrees.

qControllerDeg = zeros(numCandidates,6);
for k = 1:6
    lo = rangeDeg(k,1);
    hi = rangeDeg(k,2);
    qControllerDeg(:,k) = lo + (hi-lo)*rand(numCandidates,1);
end
end
