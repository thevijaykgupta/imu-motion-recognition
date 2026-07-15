function [net, info] = trainCNN(X_train, y_train, X_val, y_val, numClasses, varargin)
%TRAINCNN Train a 1D CNN for activity classification on RAW IMU sequence
%windows (NOT the 561-d engineered features):
%   Conv1D(64)-BN-ReLU-Pool-Drop -> Conv1D(128)-BN-ReLU-Pool-Drop ->
%   Conv1D(256)-BN-ReLU-Pool-Drop -> GlobalAveragePool -> Dense(256)-Drop ->
%   Dense(128)-Drop -> Dense(numClasses)-Softmax-Classification
%
%   [net, info] = TRAINCNN(X_train, y_train, X_val, y_val, numClasses)
%
%   X_train, X_val : Nx1 cell array, each cell a [numChannels x seqLen]
%                    matrix (the format produced by preprocessData's DL
%                    branch, e.g. pp.X_train_raw: [9 channels x 128
%                    timesteps] per UCI HAR window), OR a numeric
%                    [N x seqLen x numChannels] array.
%   y_train, y_val : categorical or numeric class labels
%
%   Name-Value options:
%       'MaxEpochs'          (40)
%       'MiniBatchSize'      (64)
%       'InitialLearnRate'   (1e-3)
%       'ValidationPatience' (8)
%
%   Author: Human Motion Recognition Using IMUs project

    p = inputParser;
    addParameter(p, 'MaxEpochs', 40, @isnumeric);
    addParameter(p, 'MiniBatchSize', 64, @isnumeric);
    addParameter(p, 'InitialLearnRate', 1e-3, @isnumeric);
    addParameter(p, 'ValidationPatience', 8, @isnumeric);
    parse(p, varargin{:});
    opt = p.Results;

    [XTrainSeq, YTrain] = toSequenceFormat(X_train, y_train);
    [XValSeq, YVal]     = toSequenceFormat(X_val, y_val);

    numChannels = size(XTrainSeq{1}, 1);
    seqLen      = size(XTrainSeq{1}, 2);
    fprintf('  CNN input: %d channels x %d timesteps (%d train / %d val sequences)\n', ...
        numChannels, seqLen, numel(XTrainSeq), numel(XValSeq));

    layers = [
        sequenceInputLayer(numChannels, 'Name', 'input', 'MinLength', min(8, seqLen))

        convolution1dLayer(3, 64, 'Padding', 'same', 'Name', 'conv1')
        batchNormalizationLayer('Name', 'bn1')
        reluLayer('Name', 'relu1')
        maxPooling1dLayer(2, 'Stride', 2, 'Name', 'pool1')
        dropoutLayer(0.3, 'Name', 'drop1')

        convolution1dLayer(3, 128, 'Padding', 'same', 'Name', 'conv2')
        batchNormalizationLayer('Name', 'bn2')
        reluLayer('Name', 'relu2')
        maxPooling1dLayer(2, 'Stride', 2, 'Name', 'pool2')
        dropoutLayer(0.3, 'Name', 'drop2')

        convolution1dLayer(3, 256, 'Padding', 'same', 'Name', 'conv3')
        batchNormalizationLayer('Name', 'bn3')
        reluLayer('Name', 'relu3')
        maxPooling1dLayer(2, 'Stride', 2, 'Name', 'pool3')
        dropoutLayer(0.3, 'Name', 'drop3')

        globalAveragePooling1dLayer('Name', 'gap')

        fullyConnectedLayer(256, 'Name', 'fc1')
        reluLayer('Name', 'relu4')
        dropoutLayer(0.4, 'Name', 'drop4')

        fullyConnectedLayer(128, 'Name', 'fc2')
        reluLayer('Name', 'relu5')
        dropoutLayer(0.3, 'Name', 'drop5')

        fullyConnectedLayer(numClasses, 'Name', 'fc3')
        softmaxLayer('Name', 'softmax')
        classificationLayer('Name', 'output')
    ];

    options = trainingOptions('adam', ...
        'MaxEpochs', opt.MaxEpochs, ...
        'MiniBatchSize', opt.MiniBatchSize, ...
        'InitialLearnRate', opt.InitialLearnRate, ...
        'ValidationData', {XValSeq, YVal}, ...
        'ValidationFrequency', 30, ...
        'ValidationPatience', opt.ValidationPatience, ...  % EarlyStopping equivalent
        'Shuffle', 'every-epoch', ...
        'ExecutionEnvironment', 'auto', ...
        'Plots', 'none', ...
        'Verbose', true);

    fprintf('Training 1D CNN...\n');
    [net, info] = trainNetwork(XTrainSeq, YTrain, layers, options);
end

% =====================================================================
function [Xseq, Y] = toSequenceFormat(X, y)
%TOSEQUENCEFORMAT Normalize input into the Nx1 cell-array of
%[numChannels x seqLen] matrices trainNetwork/classify require.
%
%   - If X is already a cell array, each cell is assumed to already be
%     [numChannels x seqLen] (this is the contract preprocessData's DL
%     branch and evaluateModels/predictActivity all share - NO further
%     transpose is applied here).
%   - If X is a numeric [N x seqLen x numChannels] array, it is permuted
%     per-sample into [numChannels x seqLen].
    if iscell(X)
        Xseq = X;
    else
        N = size(X, 1);
        Xseq = cell(N, 1);
        for i = 1:N
            sample = reshape(X(i, :, :), [size(X,2), size(X,3)]);  % [L x C]
            Xseq{i} = sample';                                      % -> [C x L]
        end
    end
    Y = categorical(y(:));
end
