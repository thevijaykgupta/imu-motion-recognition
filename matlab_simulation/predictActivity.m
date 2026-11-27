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
%                    (for boosting ensembles: normalized vote share, which
%                    is not a calibrated probability)
%       probs      : full per-class probability vector
%
%   Author: Human Motion Recognition Using IMUs project

    p = inputParser;
    addParameter(p, 'MinConfidence', 0.6, @isnumeric);
    parse(p, varargin{:});
    opt = p.Results;

    isProbCalibrated = false;

    if isa(model, 'TreeBagger')
        [yPredCell, scoreTable] = predict(model, sample);
        probs = scoreTable;
        isProbCalibrated = true;
    elseif isa(model, 'ClassificationECOC')
        % ClassificationECOC: 2nd output is NegLoss, 4th output is Posterior probability
        try
            [~, ~, ~, posterior] = predict(model, sample);
            if ~isempty(posterior) && all(~isnan(posterior(:))) && all(posterior(:) >= 0)
                probs = posterior;
                isProbCalibrated = true;
            else
                [~, negLoss] = predict(model, sample);
                probs = negLoss;
                isProbCalibrated = false;
            end
        catch
            [~, negLoss] = predict(model, sample);
            probs = negLoss;
            isProbCalibrated = false;
        end
    elseif isa(model, 'classreg.learning.classif.ClassificationModel') || isa(model, 'ClassificationEnsemble') ...
            || isa(model, 'ClassificationSVM')
        [~, scores] = predict(model, sample);
        probs = scores;
        % Check if scores are non-negative and sum roughly to 1 (valid probabilities)
        if all(probs(:) >= 0) && abs(sum(probs(:)) - 1) < 0.05
            isProbCalibrated = true;
        else
            % Boosting ensembles (e.g. AdaBoostM2) return weighted-vote
            % scores, not probabilities. Normalize them into a [0,1]
            % distribution (vote share if non-negative, otherwise softmax)
            % so `confidence` is always in [0,1]. These are NOT calibrated
            % probabilities, so the MinConfidence gate is not applied.
            s = probs(:)';
            if all(s >= 0) && sum(s) > 0
                probs = s / sum(s);
            else
                e = exp(s - max(s));
                probs = e / sum(e);
            end
            isProbCalibrated = false;
        end
    elseif isa(model, 'SeriesNetwork') || isa(model, 'DAGNetwork') || isa(model, 'dlnetwork')
        if ~iscell(sample)
            if isnumeric(sample) && ismatrix(sample) && size(sample, 1) > size(sample, 2)
                sample = {sample'};
            else
                sample = {sample};
            end
        end
        probs = predict(model, sample);
        isProbCalibrated = true;
    else
        error('predictActivity:unknownModel', 'Unrecognized model class: %s', class(model));
    end

    probs = probs(:)';
    [confidence, idx] = max(probs);

    % Only apply MinConfidence threshold if we have genuine calibrated probabilities
    if isProbCalibrated && (confidence < opt.MinConfidence)
        activity = 'UNCERTAIN';
    else
        if idx <= numel(activityLabels)
            activity = activityLabels{idx};
        else
            activity = sprintf('CLASS_%d', idx);
        end
    end
end
