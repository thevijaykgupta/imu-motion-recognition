%% MAIN - Human Motion Recognition Using IMUs
% Complete end-to-end pipeline:
%   STEP 1: Load Dataset
%   STEP 2: Preprocessing (ML: 561-d features | DL: raw 9x128 IMU windows)
%   STEP 3: Train Machine Learning models (SVM, Random Forest, Boosting)
%   STEP 4: Train Deep Learning models (1D CNN, LSTM, CNN-LSTM) on RAW signals
%   STEP 5: Evaluate all models on the official UCI HAR test set
%   STEP 6: Generate visualizations
%   STEP 7: Save trained models + preprocessing params + results
%   STEP 8: Test the end-to-end inference pipeline
%
% Requires: Statistics and Machine Learning Toolbox, Deep Learning Toolbox,
%           Signal Processing Toolbox
%
% Author: Human Motion Recognition Using IMUs project

clear; clc; close all;
addpath(genpath(pwd));

resultsDir     = fullfile(pwd, 'results');
metricsDir     = fullfile(resultsDir, 'metrics');
predictionsDir = fullfile(resultsDir, 'predictions');
logsDir        = fullfile(resultsDir, 'logs');
modelsDir      = fullfile(pwd, 'models');
datasetPath    = fullfile(pwd, 'data', 'UCI_HAR_Dataset');

for d = {resultsDir, metricsDir, predictionsDir, logsDir, modelsDir}
    if ~isfolder(d{1}), mkdir(d{1}); end
end

logFile = fullfile(logsDir, sprintf('pipeline_log_%s.txt', datestr(now, 'yyyymmdd_HHMMSS')));
diary(logFile);
diaryCleanup = onCleanup(@() diary('off'));

cfg = getConfig();
numClasses = numel(cfg.ActivityLabels);

fprintf('%s\n', repmat('=', 1, 75));
fprintf('   HUMAN MOTION RECOGNITION - COMPLETE MATLAB PIPELINE\n');
fprintf('   UCI HAR Dataset | ML & DL Models | Real-Time Inference\n');
fprintf('%s\n\n', repmat('=', 1, 75));

trainTimes = struct();
models = struct();
dlInfos = struct();

%% ===================================================================
%% STEP 1: LOADING DATASET
%% ===================================================================
fprintf('%s\nSTEP 1: LOADING DATASET\n%s\n', repmat('#',1,75), repmat('#',1,75));
dataset = loadDataset(datasetPath);

%% ===================================================================
%% STEP 2: PREPROCESSING
%% ===================================================================
fprintf('\n%s\nSTEP 2: PREPROCESSING\n%s\n', repmat('#',1,75), repmat('#',1,75));
pp = preprocessData(dataset, ...
    'FilterSignals', true, ...
    'ValSplit', cfg.ValSplit, ...
    'WindowSize', cfg.WindowLength, ...
    'Overlap', cfg.WindowOverlap, ...
    'FilterCutoff', cfg.FilterCutoff, ...
    'SamplingFrequency', cfg.SamplingFrequency, ...
    'FilterOrder', cfg.FilterOrder, ...
    'Seed', cfg.Seed, ...
    'SignalChannels', cfg.SignalChannels);

%% ===================================================================
%% STEP 3: TRAINING MACHINE LEARNING MODELS
%% ===================================================================
fprintf('\n%s\nSTEP 3: TRAINING MACHINE LEARNING MODELS\n%s\n', repmat('#',1,75), repmat('#',1,75));

try
    t0 = tic;
    models.svm = trainSVM(pp.X_train, pp.y_train, 'C', cfg.ML.SVM_C, 'KernelScale', cfg.ML.SVM_KernelScale);
    trainTimes.svm = toc(t0);
catch ME
    fprintf(2, 'SVM - Training failed\nReason: %s\n', ME.message);
    models.svm = [];
    trainTimes.svm = NaN;
end

try
    t0 = tic;
    models.rf = trainRandomForest(pp.X_train, pp.y_train, 'NumTrees', cfg.ML.RF_NumTrees, 'MaxDepth', cfg.ML.RF_MaxDepth);
    trainTimes.rf = toc(t0);
catch ME
    fprintf(2, 'Random Forest - Training failed\nReason: %s\n', ME.message);
    models.rf = [];
    trainTimes.rf = NaN;
end

try
    t0 = tic;
    models.boosting = trainXGBoostEquivalent(pp.X_train, pp.y_train, ...
        'NumLearningCycles', cfg.ML.Boost_NumLearningCycles, ...
        'MaxDepth', cfg.ML.Boost_MaxDepth, 'LearnRate', cfg.ML.Boost_LearnRate);
    trainTimes.boosting = toc(t0);
catch ME
    fprintf(2, 'Boosting Ensemble - Training failed\nReason: %s\n', ME.message);
    models.boosting = [];
    trainTimes.boosting = NaN;
end

%% ===================================================================
%% STEP 4: TRAINING DEEP LEARNING MODELS (RAW 9-channel x 128-step IMU windows)
%% ===================================================================
fprintf('\n%s\nSTEP 4: TRAINING DEEP LEARNING MODELS\n%s\n', repmat('#',1,75), repmat('#',1,75));

if ~pp.hasRawSignals
    fprintf(2, ['DL models SKIPPED - raw Inertial Signals were not available from ' ...
                'loadDataset.m (see preprocessData.m warning above). Verify ' ...
                'data/UCI_HAR_Dataset/{train,test}/Inertial Signals/*.txt exist.\n']);
    models.cnn = []; models.lstm = []; models.cnn_lstm = [];
    trainTimes.cnn = NaN; trainTimes.lstm = NaN; trainTimes.cnn_lstm = NaN;
else
    try
        t0 = tic;
        [models.cnn, dlInfos.cnn] = trainCNN(pp.X_train_raw, pp.y_train, pp.X_val_raw, pp.y_val, numClasses, ...
            'MaxEpochs', cfg.DL.MaxEpochs, 'MiniBatchSize', cfg.DL.MiniBatchSize, ...
            'InitialLearnRate', cfg.DL.InitialLearnRate, 'ValidationPatience', cfg.DL.ValidationPatience);
        trainTimes.cnn = toc(t0);
    catch ME
        fprintf(2, '1D CNN - Training failed\nReason: %s\n', ME.message);
        models.cnn = []; trainTimes.cnn = NaN;
    end

    try
        t0 = tic;
        [models.lstm, dlInfos.lstm] = trainLSTM(pp.X_train_raw, pp.y_train, pp.X_val_raw, pp.y_val, numClasses, ...
            'MaxEpochs', cfg.DL.MaxEpochs, 'MiniBatchSize', cfg.DL.MiniBatchSize, ...
            'InitialLearnRate', cfg.DL.InitialLearnRate, 'ValidationPatience', cfg.DL.ValidationPatience);
        trainTimes.lstm = toc(t0);
    catch ME
        fprintf(2, 'LSTM - Training failed\nReason: %s\n', ME.message);
        models.lstm = []; trainTimes.lstm = NaN;
    end

    try
        t0 = tic;
        [models.cnn_lstm, dlInfos.cnn_lstm] = trainCNNLSTM(pp.X_train_raw, pp.y_train, pp.X_val_raw, pp.y_val, numClasses, ...
            'MaxEpochs', cfg.DL.MaxEpochs, 'MiniBatchSize', cfg.DL.MiniBatchSize, ...
            'InitialLearnRate', cfg.DL.InitialLearnRate, 'ValidationPatience', cfg.DL.ValidationPatience);
        trainTimes.cnn_lstm = toc(t0);
    catch ME
        fprintf(2, 'CNN-LSTM - Training failed\nReason: %s\n', ME.message);
        models.cnn_lstm = []; trainTimes.cnn_lstm = NaN;
    end
end

%% ===================================================================
%% STEP 5: EVALUATING ALL MODELS
%% ===================================================================
fprintf('\n%s\nSTEP 5: EVALUATING ALL MODELS\n%s\n', repmat('#',1,75), repmat('#',1,75));

X_test_by_model = struct();
X_test_by_model.svm      = pp.X_test;
X_test_by_model.rf       = pp.X_test;
X_test_by_model.boosting = pp.X_test;
X_test_by_model.cnn      = pp.X_test_raw;
X_test_by_model.lstm     = pp.X_test_raw;
X_test_by_model.cnn_lstm = pp.X_test_raw;

results = evaluateModels(models, X_test_by_model, pp.y_test, cfg.ActivityLabels, 'TrainTimes', trainTimes);

%% ===================================================================
%% STEP 6: GENERATING VISUALIZATIONS
%% ===================================================================
fprintf('\n%s\nSTEP 6: GENERATING VISUALIZATIONS\n%s\n', repmat('#',1,75), repmat('#',1,75));
generatePlots(results, pp, cfg.ActivityLabels, resultsDir, dlInfos);

%% ===================================================================
%% STEP 7: SAVING MODELS AND RESULTS
%% ===================================================================
fprintf('\n%s\nSTEP 7: SAVING MODELS AND RESULTS\n%s\n', repmat('#',1,75), repmat('#',1,75));
saveModels(models, modelsDir, pp, cfg);

% --- results/metrics/model_comparison.csv + model_metrics.mat ---
evaluatedNames = fieldnames(results);
comparisonRows = table();
for i = 1:numel(evaluatedNames)
    name = evaluatedNames{i};
    r = results.(name);
    inputType = 'DL (raw 128x9 IMU)';
    if ismember(name, {'svm','rf','boosting'})
        inputType = 'ML (561-d features)';
    end
    row = table({name}, {inputType}, r.accuracy, mean(r.precision,'omitnan'), mean(r.recall,'omitnan'), ...
        r.f1, r.trainingTime, r.inferenceMsPerSample, ...
        'VariableNames', {'Model','Input','Accuracy','Precision','Recall','F1','TrainingTime_s','Inference_ms_per_sample'});
    comparisonRows = [comparisonRows; row]; %#ok<AGROW>
end
writetable(comparisonRows, fullfile(metricsDir, 'model_comparison.csv'));
save(fullfile(metricsDir, 'model_metrics.mat'), 'results', '-v7.3');
fprintf('  Saved %s\n', fullfile(metricsDir, 'model_comparison.csv'));
fprintf('  Saved %s\n', fullfile(metricsDir, 'model_metrics.mat'));

% --- results/predictions/<model>_test_predictions.csv ---
for i = 1:numel(evaluatedNames)
    name = evaluatedNames{i};
    r = results.(name);
    predTable = table((1:numel(r.predictions))', double(pp.y_test(:)), double(r.predictions), ...
        'VariableNames', {'Index','TrueLabel','PredictedLabel'});
    writetable(predTable, fullfile(predictionsDir, [name '_test_predictions.csv']));
end
fprintf('  Saved per-model prediction CSVs to %s\n', predictionsDir);

% --- experiment_summary.txt (populated with REAL values from this run) ---
writeExperimentSummary(fullfile(pwd, 'experiment_summary.txt'), cfg, pp, trainTimes, results);
fprintf('  Saved %s\n', fullfile(pwd, 'experiment_summary.txt'));

%% ===================================================================
%% STEP 8: TESTING INFERENCE PIPELINE
%% ===================================================================
fprintf('\n%s\nSTEP 8: TESTING INFERENCE PIPELINE\n%s\n', repmat('#',1,75), repmat('#',1,75));
fprintf('Real-time inference ready / integration pending (see prepareMATLABMobileData.m).\n');
fprintf('Running a single end-to-end (raw -> preprocess -> predict) smoke test per available model:\n\n');

inferenceLog = fullfile(predictionsDir, 'inference_demo.txt');
fid = fopen(inferenceLog, 'w');
fidCleanup = onCleanup(@() safeClose(fid));

testSampleIdx = 1;
trueLabelIdx = pp.y_test(testSampleIdx);
trueLabel = cfg.ActivityLabels{trueLabelIdx};

% NOTE: cell-array-valued fields (signalChannels, activityLabels) must be
% wrapped in an extra {} here, otherwise struct() would interpret the
% cellstr as "one struct element per cell" and build a 1xN struct array
% instead of the intended scalar struct.
preprocessingParams = struct( ...
    'mu', pp.mu, 'sigma', pp.sigma, 'rawMu', pp.rawMu, 'rawSigma', pp.rawSigma, ...
    'signalChannels', {pp.signalChannels}, 'windowSize', pp.windowSize, ...
    'samplingFrequency', pp.samplingFrequency, 'filterCutoff', pp.filterCutoff, ...
    'filterOrder', pp.filterOrder, 'activityLabels', {cfg.ActivityLabels}, ...
    'minConfidence', cfg.MinConfidence);

mlModelNames = {'svm', 'rf', 'boosting'};
for i = 1:numel(mlModelNames)
    name = mlModelNames{i};
    if isempty(models.(name)), continue; end
    rawFeatureVec = dataset.X_test(testSampleIdx, :); % RAW, unnormalized 561-d vector
    [activity, confidence] = preprocessAndPredict(models.(name), name, rawFeatureVec, preprocessingParams);
    logLine = sprintf('[%s] true=%s predicted=%s confidence=%.3f', name, trueLabel, activity, confidence);
    fprintf('  %s\n', logLine);
    if fid ~= -1, fprintf(fid, '%s\n', logLine); end
end

if pp.hasRawSignals
    rawWindow = zeros(pp.windowSize, numel(pp.signalChannels));
    for c = 1:numel(pp.signalChannels)
        rawWindow(:, c) = dataset.testSignals.(pp.signalChannels{c})(testSampleIdx, :)'; % RAW, unfiltered
    end
    dlModelNames = {'cnn', 'lstm', 'cnn_lstm'};
    for i = 1:numel(dlModelNames)
        name = dlModelNames{i};
        if isempty(models.(name)), continue; end
        [activity, confidence] = preprocessAndPredict(models.(name), name, rawWindow, preprocessingParams);
        logLine = sprintf('[%s] true=%s predicted=%s confidence=%.3f', name, trueLabel, activity, confidence);
        fprintf('  %s\n', logLine);
        if fid ~= -1, fprintf(fid, '%s\n', logLine); end
    end
end

fprintf('\n  Inference smoke-test log saved to %s\n', inferenceLog);

%% ===================================================================
fprintf('\n%s\n', repmat('=', 1, 75));
fprintf('   PIPELINE EXECUTION COMPLETED\n');
fprintf('%s\n', repmat('=', 1, 75));

fprintf('\n%-15s | %-10s | %-10s | %-14s\n', 'Model', 'Accuracy', 'F1-Score', 'Train Time (s)');
fprintf('%s\n', repmat('-', 1, 60));
for i = 1:numel(evaluatedNames)
    r = results.(evaluatedNames{i});
    fprintf('%-15s | %-10.4f | %-10.4f | %-14.1f\n', evaluatedNames{i}, r.accuracy, r.f1, r.trainingTime);
end

skipped = setdiff(fieldnames(models), evaluatedNames);
for i = 1:numel(skipped)
    if isempty(models.(skipped{i}))
        fprintf('%-15s | TRAINING FAILED / SKIPPED (see logs)\n', skipped{i});
    end
end

% =====================================================================
function safeClose(fid)
    if fid ~= -1
        fclose(fid);
    end
end
