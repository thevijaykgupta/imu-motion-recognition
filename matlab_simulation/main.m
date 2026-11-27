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

% Locate dataset automatically (supports both naming variants)
if isfolder(fullfile(pwd, 'data', 'UCI HAR Dataset'))
    datasetPath = fullfile(pwd, 'data', 'UCI HAR Dataset');
elseif isfolder(fullfile(pwd, 'data', 'UCI_HAR_Dataset'))
    datasetPath = fullfile(pwd, 'data', 'UCI_HAR_Dataset');
elseif isfolder(fullfile(pwd, '..', 'data', 'UCI HAR Dataset'))
    datasetPath = fullfile(pwd, '..', 'data', 'UCI HAR Dataset');
else
    datasetPath = fullfile(pwd, 'data', 'UCI_HAR_Dataset');
end

for d = {resultsDir, metricsDir, predictionsDir, logsDir, modelsDir}
    if ~isfolder(d{1}), mkdir(d{1}); end
end

logFile = fullfile(logsDir, sprintf('pipeline_log_%s.txt', char(datetime('now', 'Format', 'yyyyMMdd_HHmmss'))));
diary(logFile);

cfg = getConfig();
numClasses = numel(cfg.ActivityLabels);

fprintf('%s\n', repmat('=', 1, 75));
fprintf('   HUMAN MOTION RECOGNITION - COMPLETE MATLAB PIPELINE\n');
fprintf('   UCI HAR Dataset | ML & DL Models | Real-Time Inference\n');
fprintf('%s\n\n', repmat('=', 1, 75));

trainTimes = struct();
models = struct();
dlInfos = struct();
reusedModels = {};

% Opt-in RESUME mode: reuse trained models already saved in models/ instead
% of retraining them (only models whose *_model.mat is missing are trained).
% Enable with:   setenv('IMU_REUSE_MODELS','1'); main
% Default (unset) = full retraining of all six models.
reuseSavedModels = strcmp(getenv('IMU_REUSE_MODELS'), '1');
prevTrainTimes = loadPreviousTrainTimes(modelsDir, metricsDir);
if reuseSavedModels
    fprintf('RESUME MODE: previously saved models in %s will be reused where present.\n\n', modelsDir);
end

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

% Reused models are only valid if they were trained on the SAME split and
% normalization statistics as this run (deterministic via cfg.Seed).
if reuseSavedModels
    reuseSavedModels = savedParamsMatch(modelsDir, pp);
end

%% ===================================================================
%% STEP 3: TRAINING MACHINE LEARNING MODELS
%% ===================================================================
fprintf('\n%s\nSTEP 3: TRAINING MACHINE LEARNING MODELS\n%s\n', repmat('#',1,75), repmat('#',1,75));

[models, trainTimes, dlInfos, reusedModels] = reuseIfAvailable({'svm','rf','boosting','cnn','lstm','cnn_lstm'}, ...
    models, trainTimes, dlInfos, reusedModels, reuseSavedModels, modelsDir, prevTrainTimes);

if ~ismember('svm', reusedModels)
try
    t0 = tic;
    models.svm = trainSVM(pp.X_train, pp.y_train, 'C', cfg.ML.SVM_C, 'KernelScale', cfg.ML.SVM_KernelScale);
    trainTimes.svm = toc(t0);
catch ME
    fprintf(2, 'SVM - Training failed\nReason: %s\n', ME.message);
    models.svm = [];
    trainTimes.svm = NaN;
end
end

if ~ismember('rf', reusedModels)
try
    t0 = tic;
    models.rf = trainRandomForest(pp.X_train, pp.y_train, 'NumTrees', cfg.ML.RF_NumTrees, 'MaxDepth', cfg.ML.RF_MaxDepth);
    trainTimes.rf = toc(t0);
catch ME
    fprintf(2, 'Random Forest - Training failed\nReason: %s\n', ME.message);
    models.rf = [];
    trainTimes.rf = NaN;
end
end

if ~ismember('boosting', reusedModels)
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
    if ~ismember('cnn', reusedModels)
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
    end

    if ~ismember('lstm', reusedModels)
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
    end

    if ~ismember('cnn_lstm', reusedModels)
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
end

% Persist DL training histories (for training-curve plots in later resume runs)
dlNamesTrained = fieldnames(dlInfos);
for i = 1:numel(dlNamesTrained)
    nm = dlNamesTrained{i};
    if ~ismember(nm, reusedModels) && ~isempty(dlInfos.(nm))
        info = dlInfos.(nm); %#ok<NASGU>
        save(fullfile(modelsDir, [nm '_training_info.mat']), 'info');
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
numEval = numel(evaluatedNames);

modelCol = cell(numEval, 1);
inputCol = cell(numEval, 1);
accCol   = zeros(numEval, 1);
precCol  = zeros(numEval, 1);
recCol   = zeros(numEval, 1);
f1Col    = zeros(numEval, 1);
timeCol  = zeros(numEval, 1);
inferCol = zeros(numEval, 1);

for i = 1:numEval
    name = evaluatedNames{i};
    r = results.(name);
    inputType = 'DL (raw 128x9 IMU)';
    if ismember(name, {'svm','rf','boosting'})
        inputType = 'ML (561-d features)';
    end
    modelCol{i} = name;
    inputCol{i} = inputType;
    accCol(i)   = r.accuracy;
    precCol(i)  = mean(r.precision, 'omitnan');
    recCol(i)   = mean(r.recall, 'omitnan');
    f1Col(i)    = r.f1;
    timeCol(i)  = r.trainingTime;
    inferCol(i) = r.inferenceMsPerSample;
end

statusCol = cell(numEval, 1);
for i = 1:numEval
    if ismember(evaluatedNames{i}, reusedModels)
        statusCol{i} = 'REUSED_SAVED_MODEL';
    else
        statusCol{i} = 'TRAINED_THIS_RUN';
    end
end

% Models that failed to train / evaluate are listed explicitly as FAILED
allModelNames = {'svm','rf','boosting','cnn','lstm','cnn_lstm'};
failedNames = setdiff(allModelNames, evaluatedNames, 'stable');
for i = 1:numel(failedNames)
    modelCol{end+1, 1} = failedNames{i}; %#ok<SAGROW>
    if ismember(failedNames{i}, {'svm','rf','boosting'})
        inputCol{end+1, 1} = 'ML (561-d features)'; %#ok<SAGROW>
    else
        inputCol{end+1, 1} = 'DL (raw 128x9 IMU)'; %#ok<SAGROW>
    end
    accCol(end+1, 1) = NaN; precCol(end+1, 1) = NaN; recCol(end+1, 1) = NaN; %#ok<SAGROW>
    f1Col(end+1, 1) = NaN; timeCol(end+1, 1) = NaN; inferCol(end+1, 1) = NaN; %#ok<SAGROW>
    statusCol{end+1, 1} = 'FAILED'; %#ok<SAGROW>
end

comparisonRows = table(modelCol, inputCol, accCol, precCol, recCol, f1Col, timeCol, inferCol, statusCol, ...
    'VariableNames', {'Model','Input','Accuracy','Precision','Recall','F1','TrainingTime_s','Inference_ms_per_sample','Status'});

writetable(comparisonRows, fullfile(metricsDir, 'model_comparison.csv'));
try
    xlsxFile = fullfile(metricsDir, 'model_comparison.xlsx');
    if isfile(xlsxFile), delete(xlsxFile); end
    writetable(comparisonRows, xlsxFile, 'Sheet', 'ModelComparison');
    fprintf('  Saved %s\n', xlsxFile);
catch ME
    fprintf(2, '  Could not write model_comparison.xlsx: %s\n', ME.message);
end
save(fullfile(metricsDir, 'model_metrics.mat'), 'results', '-v7.3');
fprintf('  Saved %s\n', fullfile(metricsDir, 'model_comparison.csv'));
fprintf('  Saved %s\n', fullfile(metricsDir, 'model_metrics.mat'));

% --- results/metrics/per_class_metrics.csv (precision/recall/F1 per activity) ---
pcModel = {}; pcClass = {}; pcPrec = []; pcRec = []; pcF1 = []; pcSupport = [];
for i = 1:numEval
    r = results.(evaluatedNames{i});
    cm = r.confusionMat;
    for c = 1:numel(cfg.ActivityLabels)
        p_ = r.precision(c); rc_ = r.recall(c);
        if (p_ + rc_) > 0, f_ = 2 * p_ * rc_ / (p_ + rc_); else, f_ = 0; end
        pcModel{end+1, 1} = evaluatedNames{i}; %#ok<SAGROW>
        pcClass{end+1, 1} = cfg.ActivityLabels{c}; %#ok<SAGROW>
        pcPrec(end+1, 1) = p_; pcRec(end+1, 1) = rc_; pcF1(end+1, 1) = f_; %#ok<SAGROW>
        pcSupport(end+1, 1) = sum(cm(c, :)); %#ok<SAGROW>
    end
end
perClassTable = table(pcModel, pcClass, pcPrec, pcRec, pcF1, pcSupport, ...
    'VariableNames', {'Model','Activity','Precision','Recall','F1','Support'});
writetable(perClassTable, fullfile(metricsDir, 'per_class_metrics.csv'));
fprintf('  Saved %s\n', fullfile(metricsDir, 'per_class_metrics.csv'));

% --- persist measured training times (used to report times for reused models) ---
save(fullfile(modelsDir, 'training_times.mat'), 'trainTimes', 'reusedModels');

% --- results/predictions/<model>_test_predictions.csv ---
for i = 1:numel(evaluatedNames)
    name = evaluatedNames{i};
    r = results.(name);
    predTable = table((1:numel(r.predictions))', cfg.ActivityLabels(pp.y_test(:))', cellstr(r.predictions), ...
        'VariableNames', {'Index','TrueLabel','PredictedLabel'});
    writetable(predTable, fullfile(predictionsDir, [name '_test_predictions.csv']));
end
fprintf('  Saved per-model prediction CSVs to %s\n', predictionsDir);

% --- experiment_summary.txt (populated with REAL values from this run) ---
writeExperimentSummary(fullfile(pwd, 'experiment_summary.txt'), cfg, pp, trainTimes, results);
if ~isempty(reusedModels)
    fidS = fopen(fullfile(pwd, 'experiment_summary.txt'), 'a');
    if fidS ~= -1
        fprintf(fidS, ['\nNOTE: the following models were loaded from models/*_model.mat (resume mode) ' ...
            'instead of being retrained in this run; their training times were measured ' ...
            'when they were originally trained: %s\n'], strjoin(reusedModels, ', '));
        fclose(fidS);
    end
end
copyfile(fullfile(pwd, 'experiment_summary.txt'), fullfile(resultsDir, 'experiment_summary.txt'));
fprintf('  Saved %s (copy: %s)\n', fullfile(pwd, 'experiment_summary.txt'), fullfile(resultsDir, 'experiment_summary.txt'));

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

% Load saved preprocessing_params.mat from Step 7 to verify disk artifact consistency
savedParamsFile = fullfile(modelsDir, 'preprocessing_params.mat');
if isfile(savedParamsFile)
    loaded = load(savedParamsFile);
    preprocessingParams = loaded.preprocessingParams;
else
    preprocessingParams = struct( ...
        'mu', pp.mu, 'sigma', pp.sigma, 'rawMu', pp.rawMu, 'rawSigma', pp.rawSigma, ...
        'signalChannels', {pp.signalChannels}, 'windowSize', pp.windowSize, ...
        'samplingFrequency', pp.samplingFrequency, 'filterCutoff', pp.filterCutoff, ...
        'filterOrder', pp.filterOrder, 'activityLabels', {cfg.ActivityLabels}, ...
        'minConfidence', cfg.MinConfidence);
end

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

% Close diary cleanly and mirror the full console output to results/console.log
diary('off');
copyfile(logFile, fullfile(resultsDir, 'console.log'));

% =====================================================================
function safeClose(fid)
    if fid ~= -1
        fclose(fid);
    end
end

% =====================================================================
function prev = loadPreviousTrainTimes(modelsDir, metricsDir)
%Training times measured when saved models were originally trained.
    prev = struct();
    ttFile = fullfile(modelsDir, 'training_times.mat');
    if isfile(ttFile)
        s = load(ttFile, 'trainTimes');
        prev = s.trainTimes;
        return;
    end
    csvFile = fullfile(metricsDir, 'model_comparison.csv');
    if isfile(csvFile)
        try
            T = readtable(csvFile, 'TextType', 'char');
            for i = 1:height(T)
                prev.(T.Model{i}) = T.TrainingTime_s(i);
            end
        catch
        end
    end
end

% =====================================================================
function ok = savedParamsMatch(modelsDir, pp)
%Reuse is only valid if saved preprocessing stats equal this run's stats.
    ok = false;
    pf = fullfile(modelsDir, 'preprocessing_params.mat');
    if ~isfile(pf)
        fprintf(2, 'RESUME MODE disabled: %s not found.\n', pf);
        return;
    end
    s = load(pf, 'preprocessingParams');
    sp = s.preprocessingParams;
    try
        ok = isequal(size(sp.mu), size(pp.mu)) && max(abs(sp.mu(:) - pp.mu(:))) < 1e-9 ...
            && max(abs(sp.sigma(:) - pp.sigma(:))) < 1e-9;
        if pp.hasRawSignals
            ok = ok && max(abs(sp.rawMu(:) - pp.rawMu(:))) < 1e-9 ...
                    && max(abs(sp.rawSigma(:) - pp.rawSigma(:))) < 1e-9;
        end
    catch
        ok = false;
    end
    if ok
        fprintf('RESUME MODE: saved preprocessing_params match this run (same split + normalization).\n');
    else
        fprintf(2, 'RESUME MODE disabled: saved preprocessing_params differ from this run - retraining all models.\n');
    end
end

% =====================================================================
function [models, trainTimes, dlInfos, reused] = reuseIfAvailable(names, models, trainTimes, dlInfos, reused, enabled, modelsDir, prevTimes)
    if ~enabled, return; end
    for i = 1:numel(names)
        nm = names{i};
        f = fullfile(modelsDir, [nm '_model.mat']);
        if ~isfile(f), continue; end
        try
            s = load(f, 'model');
            models.(nm) = s.model;
            if isfield(prevTimes, nm), trainTimes.(nm) = prevTimes.(nm); else, trainTimes.(nm) = NaN; end
            infoFile = fullfile(modelsDir, [nm '_training_info.mat']);
            if isfile(infoFile)
                si = load(infoFile, 'info');
                dlInfos.(nm) = si.info;
            end
            reused{end+1} = nm; %#ok<AGROW>
            fprintf('  Reusing saved %-9s from %s (not retrained)\n', nm, f);
        catch ME
            fprintf(2, '  Could not reuse %s (%s) - it will be retrained.\n', nm, ME.message);
        end
    end
end
