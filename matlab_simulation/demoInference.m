%% DEMO INFERENCE - Human Motion Recognition Using IMUs
% Demonstrates loading a saved model and preprocessing parameters from disk,
% accepting a single IMU window, running the exact training preprocessing,
% and predicting the human activity without retraining any model.
%
% Usage:
%   demoInference()           % Runs demo on default models and sample window
%   demoInference(modelName)  % Runs demo with specified model ('svm', 'rf', 'cnn', etc.)
%   demoInference(modelName, k) % Uses window k of the official UCI HAR test set
%
% Author: Human Motion Recognition Using IMUs project

function [activity, confidence, probs] = demoInference(modelName, sampleIdx)
    if nargin < 1 || isempty(modelName)
        modelName = 'svm'; % Default to SVM
    end
    if nargin < 2 || isempty(sampleIdx)
        sampleIdx = 1;      % index into the official UCI HAR test set
    end

    fprintf('=================================================================\n');
    fprintf('  DEMO INFERENCE: Human Motion Recognition Using IMUs\n');
    fprintf('=================================================================\n');

    baseDir = fileparts(mfilename('fullpath'));
    modelsDir = fullfile(baseDir, 'models');
    if ~isfolder(modelsDir)
        modelsDir = fullfile(baseDir, '..', 'models');
    end

    paramsPath = fullfile(modelsDir, 'preprocessing_params.mat');
    if ~isfile(paramsPath)
        error('demoInference:missingParams', ...
            'Preprocessing parameters not found at %s. Please run main.m first to generate trained models.', paramsPath);
    end

    fprintf('1. Loading preprocessing parameters from %s...\n', paramsPath);
    loadedParams = load(paramsPath);
    if isfield(loadedParams, 'preprocessingParams')
        params = loadedParams.preprocessingParams;
    else
        params = loadedParams;
    end

    modelPath = fullfile(modelsDir, sprintf('%s_model.mat', modelName));
    if ~isfile(modelPath)
        error('demoInference:missingModel', ...
            'Model artifact not found at %s. Please run main.m first.', modelPath);
    end

    fprintf('2. Loading saved model (%s) from %s...\n', modelName, modelPath);
    loadedModel = load(modelPath);
    model = loadedModel.model;

    % Prepare a single test window
    isDL = ismember(lower(modelName), {'cnn', 'lstm', 'cnn_lstm'});
    fprintf('3. Preparing a test IMU input window (type: %s)...\n', upper(modelName));

    % Prefer a REAL window from the official UCI HAR test set (true label known);
    % fall back to a synthetic window only if the dataset is not present.
    dsCandidates = {fullfile(baseDir, '..', 'data', 'UCI HAR Dataset'), ...
                    fullfile(baseDir, 'data', 'UCI HAR Dataset'), ...
                    fullfile(baseDir, 'data', 'UCI_HAR_Dataset')};
    dsPath = '';
    for k = 1:numel(dsCandidates)
        if isfolder(dsCandidates{k}), dsPath = dsCandidates{k}; break; end
    end
    trueLabel = '';

    if ~isempty(dsPath)
        yTest = readmatrix(fullfile(dsPath, 'test', 'y_test.txt'), 'FileType', 'text');
        sampleIdx = min(max(1, sampleIdx), numel(yTest));
        trueLabel = params.activityLabels{yTest(sampleIdx)};
        if isDL
            numChan = numel(params.signalChannels);
            sampleInput = zeros(params.windowSize, numChan);
            for c = 1:numChan
                sig = readmatrix(fullfile(dsPath, 'test', 'Inertial Signals', ...
                    [params.signalChannels{c} '_test.txt']), 'FileType', 'text');
                sampleInput(:, c) = sig(sampleIdx, :)';   % RAW, unfiltered, unnormalized
            end
            fprintf('   Loaded RAW UCI HAR test window #%d: [%d timesteps x %d channels], true label = %s\n', ...
                sampleIdx, params.windowSize, numChan, trueLabel);
        else
            Xt = readmatrix(fullfile(dsPath, 'test', 'X_test.txt'), 'FileType', 'text');
            sampleInput = Xt(sampleIdx, :);                % RAW, unnormalized 561-d features
            fprintf('   Loaded RAW UCI HAR test feature vector #%d: [1 x %d], true label = %s\n', ...
                sampleIdx, numel(sampleInput), trueLabel);
        end
    elseif isDL
        % Synthetic upright walking-like window in UCI HAR units (g, rad/s),
        % gravity along device +x as in UCI HAR. Prediction is illustrative only.
        numChan = numel(params.signalChannels);
        winLen  = params.windowSize;
        t = (0:winLen-1)' / params.samplingFrequency;
        acc = [1 + 0.3 * sin(2*pi*1.8*t), 0.15 * sin(pi*1.8*t), 0.1 * cos(2*pi*1.8*t)] + 0.02 * randn(winLen, 3);
        [b, a] = butter(3, 0.3 / (params.samplingFrequency / 2), 'low');
        bodyAcc = acc - filtfilt(b, a, acc);
        gyr = [0.5 * sin(pi*1.8*t), 0.4 * cos(2*pi*1.8*t), 0.3 * sin(pi*1.8*t)] + 0.01 * randn(winLen, 3);
        sampleInput = [acc, bodyAcc, gyr];
        sampleInput = sampleInput(:, 1:numChan);
        fprintf('   Dataset not found - constructed SYNTHETIC window [%d x %d] (illustrative only)\n', winLen, numChan);
    else
        error('demoInference:noDataset', ['ML models need a real 561-d UCI HAR feature vector; ' ...
            'dataset not found under data/UCI HAR Dataset.']);
    end

    fprintf('4. Applying exact preprocessing and generating activity prediction...\n');
    [activity, confidence, probs] = preprocessAndPredict(model, modelName, sampleInput, params);

    fprintf('=================================================================\n');
    fprintf('  PREDICTION RESULTS\n');
    fprintf('=================================================================\n');
    fprintf('  Model Evaluated:        %s\n', modelName);
    fprintf('  Predicted Activity:     %s\n', activity);
    if ~isempty(trueLabel)
        fprintf('  True Activity:          %s\n', trueLabel);
    end
    if ~isnan(confidence) && confidence > 0 && confidence <= 1.0
        fprintf('  Prediction Confidence:  %.2f%%\n', confidence * 100);
    else
        fprintf('  Prediction Confidence:  [Uncalibrated / Score-based]\n');
    end
    fprintf('  Execution Status:       SUCCESS (Inference completed without retraining)\n');
    fprintf('=================================================================\n\n');
end
