function [net, info] = trainLSTM(X_train, y_train, X_val, y_val, numClasses, varargin)
%TRAINLSTM Train a stacked LSTM sequence classifier on RAW IMU sequence
%windows (NOT the 561-d engineered features):
%   LSTM(256, return_sequences) -> ReLU -> Drop -> LSTM(128, last) ->
%   ReLU -> Drop -> Dense(256)-Drop -> Dense(128)-Drop ->
%   Dense(numClasses)-Softmax-Classification
%
%   [net, info] = TRAINLSTM(X_train, y_train, X_val, y_val, numClasses)
%
%   X_train, X_val : Nx1 cell array, each cell a [numChannels x seqLen]
%                    matrix (see preprocessData's DL branch, e.g.
%                    pp.X_train_raw), OR a numeric
%                    [N x seqLen x numChannels] array.
%
%   Name-Value options: 'MaxEpochs' (40), 'MiniBatchSize' (64),
%                        'InitialLearnRate' (1e-3), 'ValidationPatience' (8)
%
%   Author: Human Motion Recognition Using IMUs project

    p = inputParser;
    addParameter(p, 'MaxEpochs', 40, @isnumeric);
    addParameter(p, 'MiniBatchSize', 64, @isnumeric);
    addParameter(p, 'InitialLearnRate', 1e-3, @isnumeric);
    addParameter(p, 'ValidationPatience', 8, @isnumeric);
    parse(p, varargin{:});
    opt = p.Results;

    [XTrainSeq, YTrain] = toSequenceFormatLSTM(X_train, y_train);
    [XValSeq, YVal]     = toSequenceFormatLSTM(X_val, y_val);

    numChannels = size(XTrainSeq{1}, 1);
    seqLen      = size(XTrainSeq{1}, 2);
    fprintf('  LSTM input: %d channels x %d timesteps (%d train / %d val sequences)\n', ...
        numChannels, seqLen, numel(XTrainSeq), numel(XValSeq));

    layers = [
        sequenceInputLayer(numChannels, 'Name', 'input')

        lstmLayer(256, 'OutputMode', 'sequence', 'Name', 'lstm1')
        reluLayer('Name', 'relu1')
        dropoutLayer(0.3, 'Name', 'drop1')

        lstmLayer(128, 'OutputMode', 'last', 'Name', 'lstm2')
        reluLayer('Name', 'relu2')
        dropoutLayer(0.3, 'Name', 'drop2')

        fullyConnectedLayer(256, 'Name', 'fc1')
        reluLayer('Name', 'relu3')
        dropoutLayer(0.4, 'Name', 'drop3')

        fullyConnectedLayer(128, 'Name', 'fc2')
        reluLayer('Name', 'relu4')
        dropoutLayer(0.3, 'Name', 'drop4')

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
        'ValidationPatience', opt.ValidationPatience, ...
        'Shuffle', 'every-epoch', ...
        'ExecutionEnvironment', 'auto', ...
        'Plots', 'none', ...
        'Verbose', true);

    fprintf('Training stacked LSTM...\n');
    [net, info] = trainNetwork(XTrainSeq, YTrain, layers, options);
end

% =====================================================================
function [Xseq, Y] = toSequenceFormatLSTM(X, y)
%TOSEQUENCEFORMATLSTM See trainCNN.m's toSequenceFormat - identical
%contract: cell input is already [numChannels x seqLen] per sample.
    if iscell(X)
        Xseq = X;
    else
        N = size(X, 1);
        Xseq = cell(N, 1);
        for i = 1:N
            sample = reshape(X(i, :, :), [size(X,2), size(X,3)]);
            Xseq{i} = sample';
        end
    end
    Y = categorical(y(:));
end
