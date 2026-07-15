function [activity, confidence, probs] = predictActivity(model, sample, activityLabels, varargin)
%PREDICTACTIVITY Predict the human activity for a single, ALREADY
%PREPROCESSED IMU sample using a trained model.
%
%   [activity, confidence, probs] = PREDICTACTIVITY(model, sample, activityLabels)
%
%   model          : a trained ML model (ClassificationECOC, TreeBagger,
%                    ClassificationEnsemble) or DL network
%                    (SeriesNetwork/DAGNetwork from trainNetwork)
%   sample         : for ML models, a 1x561 (or 1xN) feature row vector,
%                    already normalized with the SAME mu/sigma used in
%                    preprocessData (see preprocessing_params.mat /
%                    utils/zscoreApplyFeatures.m);
%                    for DL models, a [numChannels x seqLen] sequence
%                    matrix (or a 1x1 cell containing one), already
%                    filtered and normalized with the SAME rawMu/rawSigma
%                    used in preprocessData (see
%                    utils/zscoreApplyRawWindows.m)
%   activityLabels : cellstr of activity names, index-aligned with the
%                    numeric class labels used during training (1-6)
%
%   NOTE: this function does NOT perform preprocessing itself - it
%   expects `sample` to already be filtered/normalized exactly as
%   training data was. To go from a RAW, unprocessed new IMU
%   reading straight to a prediction (the full "New IMU data ->
%   preprocessing -> normalization -> model -> prediction" pipeline),
%   use preprocessAndPredict.m instead, which calls this function
%   internally after applying the saved preprocessing_params.
%
%   Name-Value options:
%       'MinConfidence' (0.6) - if the top class probability is below
%                                this threshold, activity is returned as
%                                'UNCERTAIN'
%
%   OUTPUTS
%       activity   : string, the predicted activity label
%       confidence : scalar in [0,1], probability of the predicted class
%       probs      : full per-class probability vector
%
%   Author: Human Motion Recognition Using IMUs project

    p = inputParser;
    addParameter(p, 'MinConfidence', 0.6, @isnumeric);
    parse(p, varargin{:});
    opt = p.Results;

    if isa(model, 'TreeBagger')
        [~, scoreTable] = predict(model, sample);
        probs = scoreTable;
    elseif isa(model, 'ClassificationECOC') || isa(model, 'ClassificationEnsemble') ...
            || isa(model, 'ClassificationSVM')
        [~, probs] = predict(model, sample);
    elseif isa(model, 'SeriesNetwork') || isa(model, 'DAGNetwork')
        if ~iscell(sample)
            sample = {sample};
        end
        probs = predict(model, sample);
    else
        error('predictActivity:unknownModel', 'Unrecognized model class: %s', class(model));
    end

    probs = probs(:)';
    [confidence, idx] = max(probs);

    if confidence < opt.MinConfidence
        activity = 'UNCERTAIN';
    else
        if idx <= numel(activityLabels)
            activity = activityLabels{idx};
        else
            activity = sprintf('CLASS_%d', idx);
        end
    end
end
