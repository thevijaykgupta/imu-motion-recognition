%TRAINCNNSTANDALONE  Isolated CNN training script for subprocess execution.
%   Run this script via a separate matlab -batch process so that if CNN
%   training causes a hard process crash (OOM / stack overrun) it does NOT
%   kill the main pipeline MATLAB session.
%
%   Usage (called automatically by main.m, or manually):
%     matlab -batch "cd('...matlab_simulation'); run('trainCNNStandalone.m');"
%
%   Inputs (read from disk):
%     models/cnn_training_input.mat  –  pp struct with X_train_raw, y_train,
%                                        X_val_raw, y_val; and cfg struct
%   Outputs (written to disk):
%     models/cnn_model.mat           –  trained network (variable: net)
%     models/cnn_training_result.mat –  result struct with fields:
%                                         success (logical)
%                                         trainTime (seconds)
%                                         errorMsg (string, empty on success)
%
%   Author: Human Motion Recognition Using IMUs project

fprintf('=== CNN Standalone Training ===\n');
fprintf('Started: %s\n', datetime('now','Format','yyyy-MM-dd HH:mm:ss'));

% ── load pre-saved inputs ──────────────────────────────────────────────
inputFile = fullfile(fileparts(mfilename('fullpath')), 'models', 'cnn_training_input.mat');
if ~isfile(inputFile)
    error('trainCNNStandalone:missingInput', ...
        'Input file not found: %s\nRun main.m to generate it, or call saveCNNInput.m first.', inputFile);
end

load(inputFile, 'pp', 'cfg');   % loads pp and cfg structs

numClasses = numel(unique(pp.y_train));
fprintf('Data loaded: %d train / %d val samples, %d classes\n', ...
    numel(pp.y_train), numel(pp.y_val), numClasses);

% ── train ──────────────────────────────────────────────────────────────
result.success   = false;
result.trainTime = NaN;
result.errorMsg  = '';

try
    t0 = tic;
    [net, ~] = trainCNN(pp.X_train_raw, pp.y_train, pp.X_val_raw, pp.y_val, numClasses, ...
        'MaxEpochs',          cfg.DL.MaxEpochs, ...
        'MiniBatchSize',      cfg.DL.MiniBatchSize, ...
        'InitialLearnRate',   cfg.DL.InitialLearnRate, ...
        'ValidationPatience', cfg.DL.ValidationPatience);
    result.trainTime = toc(t0);
    result.success   = true;
    fprintf('CNN training succeeded in %.1f s\n', result.trainTime);

    % save model
    modelOut = fullfile(fileparts(mfilename('fullpath')), 'models', 'cnn_model.mat');
    save(modelOut, 'net', '-v7.3');
    fprintf('CNN model saved to: %s\n', modelOut);

catch ME
    result.errorMsg = ME.message;
    fprintf(2, 'CNN training FAILED: %s\n', ME.message);
end

% ── save result struct so main.m can read status ───────────────────────
resultOut = fullfile(fileparts(mfilename('fullpath')), 'models', 'cnn_training_result.mat');
save(resultOut, 'result');
fprintf('Result written: success=%d, trainTime=%.1f s\n', result.success, result.trainTime);
fprintf('Done: %s\n', datetime('now','Format','yyyy-MM-dd HH:mm:ss'));
