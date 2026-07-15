function [activity, confidence, probs] = preprocessAndPredict(model, modelName, rawInput, preprocessingParams, varargin)
%PREPROCESSANDPREDICT End-to-end inference on ONE new, raw IMU sample:
%
%       New IMU data -> same filtering -> same normalization ->
%       correct input formatting -> model -> predicted activity + confidence
%
%   This is the orchestration layer requested by the inference-pipeline
%   requirement: predictActivity.m only handles the final "already
%   preprocessed sample -> prediction" step; this function does
%   everything upstream of that, using the EXACT SAME utility functions
%   (utils/zscoreApplyFeatures.m, utils/zscoreApplyRawWindows.m,
%   utils/butterLowpassFilter.m) that preprocessData.m used during
%   training, so there is no risk of training/inference preprocessing
%   drift.
%
%   [activity, confidence, probs] = PREPROCESSANDPREDICT(model, modelName, rawInput, preprocessingParams)
%
%   model    : a trained ML or DL model object (from loadModels.m)
%   modelName: one of {'svm','rf','boosting','cnn','lstm','cnn_lstm'} -
%              selects the ML (561-feature) or DL (raw-window) path
%   rawInput :
%       - ML models ('svm','rf','boosting'): 1x561 RAW (unnormalized)
%         engineered feature vector, in the UCI HAR official 561-feature
%         space the model was trained on. IMPORTANT: this is NOT the
%         13-d output of featureEngineering.m - see the scope note there.
%       - DL models ('cnn','lstm','cnn_lstm'): [windowLength x numChannels]
%         RAW (unfiltered, unnormalized) IMU window. Channel order MUST
%         match preprocessingParams.signalChannels (see
%         prepareMATLABMobileData.m for how to build this from a MATLAB
%         Mobile recording).
%   preprocessingParams : struct returned by loadModels.m /
%              saved by saveModels.m (mu, sigma, rawMu, rawSigma,
%              windowSize, samplingFrequency, filterCutoff, filterOrder,
%              signalChannels, activityLabels, minConfidence)
%
%   Name-Value options:
%       'MinConfidence' (preprocessingParams.minConfidence, or 0.6)
%       'ApplyFilter'   (true) - apply the same Butterworth low-pass used
%                       during training to DL raw windows before
%                       normalizing (set false if rawInput is already filtered)
%
%   Author: Human Motion Recognition Using IMUs project

    p = inputParser;
    defaultMinConf = 0.6;
    if isfield(preprocessingParams, 'minConfidence') && ~isempty(preprocessingParams.minConfidence)
        defaultMinConf = preprocessingParams.minConfidence;
    end
    addParameter(p, 'MinConfidence', defaultMinConf, @isnumeric);
    addParameter(p, 'ApplyFilter', true, @islogical);
    parse(p, varargin{:});
    opt = p.Results;

    activityLabels = preprocessingParams.activityLabels;
    mlNames = {'svm', 'rf', 'boosting', 'xgb'};

    if ismember(modelName, mlNames)
        % ---- ML branch: 561-d engineered features ----
        x = rawInput(:)';
        if numel(x) ~= numel(preprocessingParams.mu)
            error('preprocessAndPredict:featureSizeMismatch', ...
                ['ML model "%s" expects a %d-d feature vector (the UCI HAR ' ...
                 '561-feature space) but rawInput has %d elements. Custom/' ...
                 'MATLAB Mobile data cannot be fed to ML models unless the ' ...
                 'full official 561-feature recipe is recomputed for it - ' ...
                 'see the scope note in prepareMATLABMobileData.m.'], ...
                 modelName, numel(preprocessingParams.mu), numel(x));
        end
        xn = zscoreApplyFeatures(x, preprocessingParams.mu, preprocessingParams.sigma);
        [activity, confidence, probs] = predictActivity(model, xn, activityLabels, ...
            'MinConfidence', opt.MinConfidence);

    else
        % ---- DL branch: raw [windowLength x numChannels] IMU window ----
        expectedC = numel(preprocessingParams.signalChannels);
        if size(rawInput, 2) ~= expectedC
            error('preprocessAndPredict:channelMismatch', ...
                ['DL model "%s" expects a [%d x %d] (windowLength x numChannels) ' ...
                 'window but rawInput is [%d x %d]. Use prepareMATLABMobileData.m ' ...
                 'to build a correctly-shaped, %d-channel window from raw ' ...
                 'accelerometer/gyroscope data first.'], ...
                 modelName, preprocessingParams.windowSize, expectedC, ...
                 size(rawInput,1), size(rawInput,2), expectedC);
        end

        window = rawInput;
        if opt.ApplyFilter
            window = butterLowpassFilter(window', preprocessingParams.filterCutoff, ...
                preprocessingParams.samplingFrequency, preprocessingParams.filterOrder)';
        end

        rawArray = reshape(window, [1, size(window,1), size(window,2)]); % [1 x L x C]
        seqCell = zscoreApplyRawWindows(rawArray, preprocessingParams.rawMu, preprocessingParams.rawSigma);

        [activity, confidence, probs] = predictActivity(model, seqCell{1}, activityLabels, ...
            'MinConfidence', opt.MinConfidence);
    end
end
