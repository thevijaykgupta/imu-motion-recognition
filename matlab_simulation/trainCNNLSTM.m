function [net, info] = trainCNNLSTM(X_train, y_train, X_val, y_val, numClasses, varargin)
%TRAINCNNLSTM Train the hybrid CNN-LSTM classifier on RAW IMU sequence
%windows (NOT the 561-d engineered features). The 1D CNN front-end learns
%local temporal/inter-channel patterns and downsamples the sequence; its
%multi-channel output feeds directly into the LSTM back-end, which models
%longer-range temporal dependencies:
%
%   SequenceInput(numChannels) ->
%   Conv1D(64)-BN-ReLU-Pool -> Conv1D(128)-BN-ReLU-Pool ->
%   [128-channel x seqLen/4 feature sequence] ->
%   LSTM(256, return_sequences)-Drop -> LSTM(128, last)-Drop ->
%   Dense(256)-Drop -> Dense(128)-Drop -> Dense(numClasses)-Softmax
%
%   [net, info] = TRAINCNNLSTM(X_train, y_train, X_val, y_val, numClasses)
%
%   X_train, X_val : Nx1 cell array, each cell a [numChannels x seqLen]
%                    matrix (see preprocessData's DL branch, e.g.
%                    pp.X_train_raw: 9 IMU channels x 128 timesteps per
%                    UCI HAR window), OR a numeric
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

    [XTrainSeq, YTrain] = toSequenceFormatCL(X_train, y_train);
    [XValSeq, YVal]     = toSequenceFormatCL(X_val, y_val);

    numChannels = size(XTrainSeq{1}, 1);
    seqLen      = size(XTrainSeq{1}, 2);
    fprintf('  CNN-LSTM input: %d channels x %d timesteps (%d train / %d val sequences)\n', ...
        numChannels, seqLen, numel(XTrainSeq), numel(XValSeq));

    layers = [
        sequenceInputLayer(numChannels, 'Name', 'input')

        % --- CNN front-end: local temporal / cross-channel feature extraction ---
        convolution1dLayer(3, 64, 'Padding', 'same', 'Name', 'conv1')
        batchNormalizationLayer('Name', 'bn1')
        reluLayer('Name', 'relu1')
        maxPooling1dLayer(2, 'Stride', 2, 'Name', 'pool1')

        convolution1dLayer(3, 128, 'Padding', 'same', 'Name', 'conv2')
        batchNormalizationLayer('Name', 'bn2')
        reluLayer('Name', 'relu2')
        maxPooling1dLayer(2, 'Stride', 2, 'Name', 'pool2')
        % Output here is a [128-channel x seqLen/4] feature sequence -
        % feeds directly into the LSTM back-end below (no reshape needed;
        % MATLAB's lstmLayer infers its input size automatically).

        % --- LSTM back-end: longer-range temporal dependency modelling ---
        lstmLayer(256, 'OutputMode', 'sequence', 'Name', 'lstm1')
        dropoutLayer(0.3, 'Name', 'drop_lstm1')

        lstmLayer(128, 'OutputMode', 'last', 'Name', 'lstm2')
        dropoutLayer(0.3, 'Name', 'drop_lstm2')

        % --- Dense classification head ---
        fullyConnectedLayer(256, 'Name', 'fc1')
        reluLayer('Name', 'relu3')
        dropoutLayer(0.4, 'Name', 'drop1')

        fullyConnectedLayer(128, 'Name', 'fc2')
        reluLayer('Name', 'relu4')
        dropoutLayer(0.3, 'Name', 'drop2')

        fullyConnectedLayer(numClasses, 'Name', 'fc3')
        softmaxLayer('Name', 'softmax')
        classificationLayer('Name', 'output')
    ];

    options = trainingOptions('adam', ...
        'MaxEpochs', opt.MaxEpochs, ...
        'MiniBatchSize', opt.MiniBatchSize, ...
        'InitialLearnRate', opt.InitialLearnRate, ...
        'LearnRateSchedule', 'piecewise', ...
        'LearnRateDropFactor', 0.5, ...
        'LearnRateDropPeriod', 15, ...        % ReduceLROnPlateau-style decay
        'ValidationData', {XValSeq, YVal}, ...
        'ValidationFrequency', 30, ...
        'ValidationPatience', opt.ValidationPatience, ...
        'Shuffle', 'every-epoch', ...
        'ExecutionEnvironment', 'auto', ...
        'Plots', 'none', ...
        'Verbose', true);

    fprintf('Training CNN-LSTM hybrid model...\n');
    [net, info] = trainNetwork(XTrainSeq, YTrain, layers, options);
end

% =====================================================================
function [Xseq, Y] = toSequenceFormatCL(X, y)
%TOSEQUENCEFORMATCL See trainCNN.m's toSequenceFormat - identical
%contract: cell input is already [numChannels x seqLen] per sample.
%
%   NOTE (fix): earlier revisions of this file flattened every sample to
%   a single-channel [1 x N] row via reshape(x,1,[]), which silently
%   collapsed all 9 IMU channels into one and is the root cause behind
%   errors like "sequence length of the input data (1) must be >= the
%   MinLength property" - a symptom of feeding non-temporal or
%   mis-shaped data into the sequence input layer. That reshape has been
%   removed; genuine multi-channel [numChannels x seqLen] windows now
%   flow straight through.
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
