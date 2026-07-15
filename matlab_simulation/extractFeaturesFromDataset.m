function featureMatrix = extractFeaturesFromDataset(X_data, windowSize, overlap)
%EXTRACTFEATURESFROMDATASET Apply featureEngineering() over sliding
%windows of each row (sample) in X_data and average across windows.
%
%   NOT MODIFIED from the original implementation. See the scope note in
%   featureEngineering.m - this produces a 13-d feature vector per
%   sample, NOT the official UCI HAR 561-d feature space.
%
%   featureMatrix = EXTRACTFEATURESFROMDATASET(X_data, windowSize, overlap)
%
%   X_data      : [N x L] matrix, one raw signal per row
%   windowSize  : samples per window (default: getConfig().WindowLength)
%   overlap     : fractional overlap between consecutive windows
%                 (default: getConfig().WindowOverlap)
%
%   Returns [N x 13] feature matrix.
%
%   Author: Human Motion Recognition Using IMUs project

    if nargin < 2 || isempty(windowSize)
        cfg = getConfig();
        windowSize = cfg.WindowLength;
    end
    if nargin < 3 || isempty(overlap)
        cfg = getConfig();
        overlap = cfg.WindowOverlap;
    end

    step = round(windowSize * (1 - overlap));
    if step < 1, step = 1; end

    [N, L] = size(X_data);
    featureMatrix = zeros(N, 13);

    for n = 1:N
        sample = X_data(n, :)';
        starts = 1:step:(L - windowSize + 1);
        if isempty(starts)
            % sample shorter than one window - use whole sample
            featureMatrix(n, :) = featureEngineering(sample);
            continue;
        end
        winFeats = zeros(numel(starts), 13);
        for w = 1:numel(starts)
            s = starts(w);
            window = sample(s:s + windowSize - 1);
            winFeats(w, :) = featureEngineering(window);
        end
        featureMatrix(n, :) = mean(winFeats, 1);
    end
end
