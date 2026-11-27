function results = evaluateModels(models, X_test, y_test, activityLabels, varargin)
%EVALUATEMODELS Evaluate one or more trained models on a held-out test
%set: accuracy, per-class precision/recall/F1, macro-F1, confusion
%matrix, and measured inference time.
%
%   results = EVALUATEMODELS(models, X_test, y_test, activityLabels)
%
%   models : struct where each field is a trained model, e.g.
%            models.svm, models.rf, models.boosting, models.cnn,
%            models.lstm, models.cnn_lstm
%            (ML models: ClassificationECOC/TreeBagger/ClassificationEnsemble
%             DL models: SeriesNetwork/DAGNetwork from trainNetwork)
%   X_test : struct with matching field names holding each model's
%            appropriately-shaped test input (normalized 561-d feature
%            matrix for ML; Nx1 cell array of [numChannels x seqLen] for DL)
%   y_test : ground-truth labels (numeric or categorical), shared across
%            all models unless X_test carries model-specific labels
%
%   Name-Value options:
%       'TrainTimes' (struct) - optional struct with the same field names
%                     as `models`, each a training-time-in-seconds scalar
%                     captured by main.m; merged into results.(name).trainingTime
%
%   Returns results (struct) with one sub-struct per model containing:
%       accuracy, f1, precision, recall, confusionMat, predictions,
%       inferenceTime (seconds, measured here), trainingTime (seconds,
%       if supplied via 'TrainTimes'), type ('ML'/'DL')
%
%   Author: Human Motion Recognition Using IMUs project

    p = inputParser;
    addParameter(p, 'TrainTimes', struct());
    parse(p, varargin{:});
    trainTimes = p.Results.TrainTimes;

    modelNames = fieldnames(models);
    results = struct();

    yTestCat = toCategorical(y_test);
    classNames = categories(yTestCat);

    fprintf('\n%s\n', repmat('=', 1, 70));
    fprintf('MODEL PERFORMANCE COMPARISON\n');
    fprintf('%s\n', repmat('=', 1, 70));
    fprintf('%-15s | %-6s | %-10s | %-10s | %-12s\n', 'Model', 'Type', 'Accuracy', 'F1-Score', 'Infer(ms/smp)');
    fprintf('%s\n', repmat('-', 1, 70));

    for i = 1:numel(modelNames)
        name = modelNames{i};
        model = models.(name);
        if isempty(model)
            fprintf('%-15s | SKIPPED (training failed - see logs)\n', name);
            continue;
        end

        if isfield(X_test, name)
            Xt = X_test.(name);
        else
            Xt = X_test; % single shared input
        end

        try
            nSamples = numSamples(Xt);
            t0 = tic;
            [yPred, modelType] = predictWithModel(model, Xt);
            elapsed = toc(t0);
            inferMsPerSample = 1000 * elapsed / max(nSamples, 1);

            yPredCat = toCategorical(yPred);

            % Align categories for fair comparison
            yPredCat = setcats(yPredCat, classNames);
            yTrueCat = setcats(yTestCat, classNames);

            acc = mean(yPredCat == yTrueCat);
            confMat = confusionmat(yTrueCat, yPredCat, 'Order', classNames);

            [precision, recall, f1] = perClassMetrics(confMat);
            macroF1 = mean(f1, 'omitnan');

            results.(name).accuracy = acc;
            results.(name).f1 = macroF1;
            results.(name).precision = precision;
            results.(name).recall = recall;
            results.(name).confusionMat = confMat;
            results.(name).predictions = yPredCat;
            results.(name).type = modelType;
            results.(name).inferenceTime = elapsed;
            results.(name).inferenceMsPerSample = inferMsPerSample;
            if isfield(trainTimes, name)
                results.(name).trainingTime = trainTimes.(name);
            else
                results.(name).trainingTime = NaN;
            end

            fprintf('%-15s | %-6s | %-10.4f | %-10.4f | %-12.3f\n', name, modelType, acc, macroF1, inferMsPerSample);
        catch ME
            fprintf(2, '%-15s | EVALUATION FAILED: %s\n', name, ME.message);
        end
    end
    fprintf('%s\n', repmat('=', 1, 70));

    % Identify best model (only among models that actually trained/evaluated)
    evaluatedNames = fieldnames(results);
    if isempty(evaluatedNames)
        warning('evaluateModels:noModels', 'No models were successfully evaluated.');
        return;
    end
    accs = structfun(@(s) s.accuracy, results);
    [bestAcc, bestIdx] = max(accs);
    fprintf('\nBest Model: %s (%.2f%% accuracy)\n', evaluatedNames{bestIdx}, bestAcc * 100);

    if nargin >= 4 && ~isempty(activityLabels)
        printClassificationReport(results.(evaluatedNames{bestIdx}).confusionMat, ...
            activityLabels, evaluatedNames{bestIdx});
    end
end

% =====================================================================
function n = numSamples(Xt)
    if iscell(Xt)
        n = numel(Xt);
    else
        n = size(Xt, 1);
    end
end

% =====================================================================
function [yPred, modelType] = predictWithModel(model, Xt)
    if isa(model, 'TreeBagger')
        modelType = 'ML';
        yPredCell = predict(model, Xt);
        yPred = str2double(yPredCell);
    elseif isa(model, 'ClassificationECOC') || isa(model, 'ClassificationEnsemble') ...
            || isa(model, 'ClassificationSVM') || isa(model, 'classreg.learning.classif.ClassificationModel')
        modelType = 'ML';
        yPred = predict(model, Xt);
    elseif isa(model, 'SeriesNetwork') || isa(model, 'DAGNetwork') || isa(model, 'dlnetwork')
        modelType = 'DL';
        if iscell(Xt)
            yPred = classify(model, Xt);
        else
            yPred = classify(model, toSequenceFormat(Xt));
        end
    else
        error('evaluateModels:unknownModel', 'Unrecognized model class: %s', class(model));
    end
end

% =====================================================================
function cat = toCategorical(y)
    if iscategorical(y)
        cat = y;
    else
        cat = categorical(y(:));
    end
end

% =====================================================================
function [precision, recall, f1] = perClassMetrics(confMat)
    n = size(confMat, 1);
    precision = zeros(n, 1);
    recall = zeros(n, 1);
    f1 = zeros(n, 1);
    for c = 1:n
        tp = confMat(c, c);
        fp = sum(confMat(:, c)) - tp;
        fn = sum(confMat(c, :)) - tp;
        precision(c) = tp / max(tp + fp, eps);
        recall(c)    = tp / max(tp + fn, eps);
        f1(c) = 2 * precision(c) * recall(c) / max(precision(c) + recall(c), eps);
    end
end

% =====================================================================
function printClassificationReport(confMat, activityLabels, modelName)
    fprintf('\nClassification Report: %s\n', modelName);
    fprintf('%s\n', repmat('-', 1, 60));
    fprintf('%-20s %-10s %-10s %-10s\n', 'Activity', 'Precision', 'Recall', 'F1-Score');
    [precision, recall, f1] = perClassMetrics(confMat);
    for c = 1:numel(activityLabels)
        fprintf('%-20s %-10.4f %-10.4f %-10.4f\n', activityLabels{c}, ...
            precision(c), recall(c), f1(c));
    end
    fprintf('%s\n', repmat('-', 1, 60));
end
