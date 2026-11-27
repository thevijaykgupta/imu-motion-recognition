function [Xseq, Y] = toSequenceFormat(X, y)
%TOSEQUENCEFORMAT Normalize sequence input into the Nx1 cell-array of
%[numChannels x seqLen] matrices expected by MATLAB Deep Learning Toolbox
%sequence and 1D-convolution networks (trainNetwork, dlnetwork, etc.).
%
%   [Xseq, Y] = TOSEQUENCEFORMAT(X, y)
%
%   Inputs:
%       X : Nx1 cell array where each cell is [numChannels x seqLen], OR
%           numeric [N x windowLength x numChannels] array (standard raw IMU
%           format). If numeric, it will be converted into Nx1 cell array with
%           transposed channels-first orientation [numChannels x seqLen].
%       y : (Optional) N-element vector of class labels (numeric or categorical).
%
%   Outputs:
%       Xseq : Nx1 cell array, each element is [numChannels x seqLen]
%       Y    : (Optional) Nx1 categorical column vector of labels
%
%   Author: Human Motion Recognition Using IMUs project

    if iscell(X)
        Xseq = X;
    elseif isnumeric(X) && ndims(X) == 3
        % [N x windowLength x numChannels] -> Nx1 cell array of [numChannels x windowLength]
        [N, winLen, numChan] = size(X);
        Xseq = cell(N, 1);
        for i = 1:N
            sample = squeeze(X(i, :, :)); % [winLen x numChan]
            Xseq{i} = sample';             % [numChan x winLen]
        end
    elseif isnumeric(X) && ismatrix(X)
        % Single window [winLen x numChan] or [numChan x winLen]
        if size(X, 1) > size(X, 2)
            Xseq = {X'};
        else
            Xseq = {X};
        end
    else
        error('toSequenceFormat:invalidInput', ...
            'Input X must be an Nx1 cell array or a 3D numeric array [N x seqLen x numChannels]');
    end

    if nargin >= 2 && ~isempty(y)
        if iscategorical(y)
            Y = y(:);
        else
            Y = categorical(y(:));
        end
    else
        Y = [];
    end
end
