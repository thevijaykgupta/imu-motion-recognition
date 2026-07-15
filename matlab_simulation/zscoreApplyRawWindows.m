function seqCell = zscoreApplyRawWindows(rawArray, mu, sigma)
%ZSCOREAPPLYRAWWINDOWS Convert a [N x L x C] raw-signal-window array into
%an Nx1 cell array of per-channel-normalized [C x L] matrices
%(channels-by-time), the exact format MATLAB's
%sequenceInputLayer/trainNetwork/classify expect per sample.
%
%   seqCell = ZSCOREAPPLYRAWWINDOWS(rawArray, mu, sigma)
%
%   rawArray  : [N x L x C] numeric array (N windows, L timesteps, C channels)
%   mu, sigma : 1xC row vectors, per-channel statistics fit on TRAINING
%               data only by preprocessData.m and persisted via
%               saveModels.m - SINGLE SOURCE OF TRUTH used by
%               preprocessData.m (training), predictActivity.m and
%               prepareMATLABMobileData.m (inference), so training-time
%               and inference-time normalization can never drift apart.
%
%   Author: Human Motion Recognition Using IMUs project

    [N, L, C] = size(rawArray);
    seqCell = cell(N, 1);
    for i = 1:N
        window = reshape(rawArray(i, :, :), [L, C]);  % [L x C]
        window = (window - mu) ./ sigma;                % broadcast per channel
        seqCell{i} = window';                            % -> [C x L]
    end
end
