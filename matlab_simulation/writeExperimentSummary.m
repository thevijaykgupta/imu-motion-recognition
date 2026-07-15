function writeExperimentSummary(outFile, cfg, pp, trainTimes, results)
%WRITEEXPERIMENTSUMMARY Write a reproducibility summary populated with
%REAL values captured during THIS run (MATLAB version, actual split
%sizes, actual timings, actual hyperparameters) - never fabricated.
%
%   WRITEEXPERIMENTSUMMARY(outFile, cfg, pp, trainTimes, results)
%
%   Author: Human Motion Recognition Using IMUs project

    fid = fopen(outFile, 'w');
    if fid == -1
        warning('writeExperimentSummary:cannotOpen', 'Could not open %s for writing.', outFile);
        return;
    end
    c = onCleanup(@() fclose(fid));

    v = ver('MATLAB');
    if isempty(v)
        matlabVersionStr = 'UNKNOWN (ver(''MATLAB'') returned nothing)';
    else
        matlabVersionStr = sprintf('%s (Release %s)', v(1).Version, v(1).Release);
    end

    toolboxes = ver;
    toolboxNames = {toolboxes.Name};

    fprintf(fid, '%s\n', repmat('=', 1, 70));
    fprintf(fid, 'HUMAN MOTION RECOGNITION - EXPERIMENT SUMMARY\n');
    fprintf(fid, 'Generated: %s\n', datestr(now, 'yyyy-mm-dd HH:MM:SS'));
    fprintf(fid, '%s\n\n', repmat('=', 1, 70));

    fprintf(fid, '--- Environment ---\n');
    fprintf(fid, 'MATLAB version: %s\n', matlabVersionStr);
    fprintf(fid, 'Detected toolboxes:\n');
    for i = 1:numel(toolboxNames)
        fprintf(fid, '  - %s\n', toolboxNames{i});
    end
    fprintf(fid, '\n');

    fprintf(fid, '--- Dataset ---\n');
    fprintf(fid, 'Source: UCI Human Activity Recognition Using Smartphones Dataset\n');
    fprintf(fid, 'Activities (6): %s\n', strjoin(cfg.ActivityLabels, ', '));
    fprintf(fid, 'ML branch (561-d engineered features):\n');
    fprintf(fid, '  Train: %d | Validation: %d | Test (official UCI HAR test set): %d\n', ...
        size(pp.X_train,1), size(pp.X_val,1), size(pp.X_test,1));
    if pp.hasRawSignals
        fprintf(fid, 'DL branch (raw %d-channel x %d-timestep IMU windows):\n', ...
            numel(pp.signalChannels), pp.windowSize);
        fprintf(fid, '  Train: %d | Validation: %d | Test: %d\n', ...
            numel(pp.X_train_raw), numel(pp.X_val_raw), numel(pp.X_test_raw));
        fprintf(fid, '  Channels (order): %s\n', strjoin(pp.signalChannels, ', '));
    else
        fprintf(fid, 'DL branch: UNAVAILABLE (raw Inertial Signals not found in dataset folder)\n');
    end
    fprintf(fid, '\n');

    fprintf(fid, '--- Reproducibility ---\n');
    fprintf(fid, 'Random seed: %d\n', pp.seed);
    fprintf(fid, '\n');

    fprintf(fid, '--- Preprocessing parameters ---\n');
    fprintf(fid, 'Sampling frequency: %.1f Hz\n', pp.samplingFrequency);
    fprintf(fid, 'Window length: %d samples (%.2f s)\n', pp.windowSize, pp.windowSize / pp.samplingFrequency);
    fprintf(fid, 'Window overlap: %.0f%%\n', pp.overlap * 100);
    fprintf(fid, 'Low-pass filter cutoff: %.1f Hz (order %d Butterworth, zero-phase)\n', pp.filterCutoff, pp.filterOrder);
    fprintf(fid, 'Validation split: %.0f%% of the official UCI HAR training set\n', cfg.ValSplit * 100);
    fprintf(fid, 'Feature normalization (ML): z-score, fit on TRAIN split only\n');
    fprintf(fid, 'Signal normalization (DL): per-channel z-score, fit on TRAIN split only\n');
    fprintf(fid, '\n');

    fprintf(fid, '--- Model hyperparameters ---\n');
    fprintf(fid, 'SVM: RBF kernel, C=%.0f, KernelScale=%s\n', cfg.ML.SVM_C, num2str(cfg.ML.SVM_KernelScale));
    fprintf(fid, 'Random Forest: %d trees, max depth %d\n', cfg.ML.RF_NumTrees, cfg.ML.RF_MaxDepth);
    fprintf(fid, 'Boosting: AdaBoostM2, %d cycles, weak-learner depth %d, learn rate %.2f\n', ...
        cfg.ML.Boost_NumLearningCycles, cfg.ML.Boost_MaxDepth, cfg.ML.Boost_LearnRate);
    fprintf(fid, 'DL (CNN/LSTM/CNN-LSTM): MaxEpochs=%d, MiniBatchSize=%d, InitialLearnRate=%.1e, ValidationPatience=%d, Optimizer=Adam\n', ...
        cfg.DL.MaxEpochs, cfg.DL.MiniBatchSize, cfg.DL.InitialLearnRate, cfg.DL.ValidationPatience);
    fprintf(fid, '\n');

    if nargin >= 4 && ~isempty(trainTimes)
        fprintf(fid, '--- Measured training time (this run) ---\n');
        names = fieldnames(trainTimes);
        for i = 1:numel(names)
            t = trainTimes.(names{i});
            if isnan(t)
                fprintf(fid, '  %-15s : FAILED (see logs/training_log.txt)\n', names{i});
            else
                fprintf(fid, '  %-15s : %.1f s\n', names{i}, t);
            end
        end
        fprintf(fid, '\n');
    end

    if nargin >= 5 && ~isempty(results)
        fprintf(fid, '--- Measured test-set results (this run) ---\n');
        names = fieldnames(results);
        for i = 1:numel(names)
            r = results.(names{i});
            fprintf(fid, '  %-15s : accuracy=%.4f  macroF1=%.4f  inference=%.3f ms/sample\n', ...
                names{i}, r.accuracy, r.f1, r.inferenceMsPerSample);
        end
        fprintf(fid, '\n');
    end

    fprintf(fid, '%s\n', repmat('=', 1, 70));
end
