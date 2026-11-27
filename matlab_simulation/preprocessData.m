function pp = preprocessData(dataset, varargin)
%PREPROCESSDATA Filter, normalize, window and split IMU data into the TWO
%representations this project needs, kept strictly separate:
%
%   1. ML branch  - the precomputed [N x 561] engineered-feature matrices
%                    (X_train/X_val/X_test), z-score normalized with
%                    statistics fit on the TRAIN split only.
%   2. DL branch  - the raw [numChannels x windowLength] Inertial Signal
%                    windows (X_train_raw/X_val_raw/X_test_raw, one cell
%                    array per split), Butterworth-filtered and
%                    per-channel z-score normalized with statistics fit
%                    on the TRAIN split only. THESE, NOT THE 561 FEATURES,
%                    are what the CNN/LSTM/CNN-LSTM models must train on.
%
%   The train/validation split indices are computed ONCE from the 561-d
%   feature matrix's row order and reused for the raw-signal split, since
%   the UCI HAR distribution guarantees row-for-row alignment between
%   X_train.txt and every Inertial Signals/*_train.txt file (same window,
%   same order). This keeps ML and DL branches evaluated on identical
%   train/val membership.
%
%   pp = PREPROCESSDATA(dataset) applies the pipeline with getConfig()
%   defaults. Override any parameter via name-value pairs, e.g.:
%
%       cfg = getConfig();
%       pp = preprocessData(dataset, 'ValSplit', cfg.ValSplit, ...
%               'WindowSize', cfg.WindowLength, 'Overlap', cfg.WindowOverlap, ...
%               'FilterCutoff', cfg.FilterCutoff, 'SamplingFrequency', cfg.SamplingFrequency, ...
%               'FilterOrder', cfg.FilterOrder, 'Seed', cfg.Seed, ...
%               'SignalChannels', cfg.SignalChannels);
%
%   Name-Value options:
%       'FilterSignals'     (true)  - apply Butterworth LPF to raw signals
%       'ValSplit'          (0.15)  - fraction of training data held out
%                                     for validation
%       'WindowSize'        (128)   - samples per window
%       'Overlap'           (0.5)   - fractional overlap (documented; the
%                                     UCI HAR windows are already fixed at
%                                     this overlap - used by
%                                     prepareMATLABMobileData.m for new data)
%       'FilterCutoff'      (5)     - Hz, low-pass cutoff
%       'SamplingFrequency' (50)    - Hz
%       'FilterOrder'       (4)     - Butterworth filter order
%       'Seed'              (42)    - RNG seed for reproducible splits
%       'SignalChannels'    ({})    - cellstr of channel field names to use;
%                                     defaults to all fields present in
%                                     dataset.trainSignals
%
%   OUTPUT pp (struct):
%       X_train, y_train, X_val, y_val, X_test, y_test   - normalized
%                                                            561-d ML features
%       mu, sigma                                        - ML scaler params
%       X_train_raw, X_val_raw, X_test_raw               - Nx1 cell arrays of
%                                                            normalized
%                                                            [numChannels x
%                                                            windowLength] DL
%                                                            input sequences
%       rawMu, rawSigma                                  - per-channel DL
%                                                            scaler params
%       signalChannels                                   - channel name/order
%       windowSize, overlap, samplingFrequency, filterCutoff
%       trainIdx, valIdx                                 - indices into the
%                                                            official UCI HAR
%                                                            TRAIN split (for
%                                                            leakage auditing)
%       hasRawSignals                                    - false if the
%                                                            Inertial Signals
%                                                            folder was
%                                                            missing (DL
%                                                            branch unavailable)
%
%   Author: Human Motion Recognition Using IMUs project

    p = inputParser;
    addParameter(p, 'FilterSignals', true, @islogical);
    addParameter(p, 'ValSplit', 0.15, @isnumeric);
    addParameter(p, 'WindowSize', 128, @isnumeric);
    addParameter(p, 'Overlap', 0.5, @isnumeric);
    addParameter(p, 'FilterCutoff', 5, @isnumeric);
    addParameter(p, 'SamplingFrequency', 50, @isnumeric);
    addParameter(p, 'FilterOrder', 4, @isnumeric);
    addParameter(p, 'Seed', 42, @isnumeric);
    addParameter(p, 'SignalChannels', {}, @iscell);
    parse(p, varargin{:});
    opt = p.Results;

    rng(opt.Seed);

    pp = struct();
    pp.windowSize         = opt.WindowSize;
    pp.overlap             = opt.Overlap;
    pp.samplingFrequency   = opt.SamplingFrequency;
    pp.filterCutoff        = opt.FilterCutoff;
    pp.filterOrder          = opt.FilterOrder;
    pp.seed                 = opt.Seed;

    %% --- Determine which raw signal channels are available -------------
    trainSignals = dataset.trainSignals;
    testSignals  = dataset.testSignals;

    signalTypes = opt.SignalChannels;
    if isempty(signalTypes)
        signalTypes = fieldnames(trainSignals);
    end
    hasRaw = ~isempty(signalTypes) && ~isempty(fieldnames(trainSignals)) ...
             && all(isfield(trainSignals, signalTypes)) && all(isfield(testSignals, signalTypes));
    pp.signalChannels = signalTypes(:)';

    %% --- Filter raw inertial signals (if available) ---------------------
    if hasRaw && opt.FilterSignals
        fprintf(['Applying Butterworth low-pass filter (cutoff=%.1f Hz, ' ...
                  'fs=%.0f Hz, order=%d) to %d raw signal channels...\n'], ...
            opt.FilterCutoff, opt.SamplingFrequency, opt.FilterOrder, numel(signalTypes));
        for i = 1:numel(signalTypes)
            fn = signalTypes{i};
            trainSignals.(fn) = butterLowpassFilter(trainSignals.(fn), ...
                opt.FilterCutoff, opt.SamplingFrequency, opt.FilterOrder);
            testSignals.(fn)  = butterLowpassFilter(testSignals.(fn), ...
                opt.FilterCutoff, opt.SamplingFrequency, opt.FilterOrder);
        end
    end

    %% --- Train / validation split (shared by ML and DL branches) --------
    % Split indices are drawn once, from the OFFICIAL UCI HAR TRAIN set
    % only. The official TEST set is never touched here - it stays fully
    % held out for evaluateModels.m, preventing test leakage into either
    % training or normalization-statistic fitting.
    % Uses stratified partitioning to ensure every activity class is represented.
    N = size(dataset.X_train, 1);
    try
        cv = cvpartition(dataset.y_train, 'Holdout', opt.ValSplit, 'Stratify', true);
        valIdx   = find(test(cv));
        trainIdx = find(training(cv));
    catch
        % Fallback if cvpartition fails or is unavailable
        idx = randperm(N);
        nVal = round(opt.ValSplit * N);
        valIdx   = idx(1:nVal);
        trainIdx = idx(nVal+1:end);
    end

    pp.trainIdx = trainIdx;
    pp.valIdx   = valIdx;

    %% =====================================================================
    %% ML BRANCH: 561-d engineered features
    %% =====================================================================
    X_train_raw = dataset.X_train(trainIdx, :);
    y_train     = dataset.y_train(trainIdx, :);
    X_val_raw   = dataset.X_train(valIdx, :);
    y_val       = dataset.y_train(valIdx, :);
    X_test_raw  = dataset.X_test;
    y_test      = dataset.y_test;

    mu    = mean(X_train_raw, 1);
    sigma = std(X_train_raw, 0, 1);
    sigma(sigma == 0) = 1;  % guard against divide-by-zero on constant cols

    pp.X_train = zscoreApplyFeatures(X_train_raw, mu, sigma);
    pp.X_val   = zscoreApplyFeatures(X_val_raw,   mu, sigma);
    pp.X_test  = zscoreApplyFeatures(X_test_raw,  mu, sigma);
    pp.y_train = y_train;
    pp.y_val   = y_val;
    pp.y_test  = y_test;
    pp.mu    = mu;
    pp.sigma = sigma;

    fprintf('ML branch (561-d engineered features): Train %d | Val %d | Test %d samples\n', ...
        size(pp.X_train,1), size(pp.X_val,1), size(pp.X_test,1));

    %% =====================================================================
    %% DL BRANCH: raw [numChannels x windowLength] IMU sequences
    %% =====================================================================
    pp.hasRawSignals = hasRaw;
    if hasRaw
        fprintf('Building raw IMU sequence windows for DL branch (%d channels x %d timesteps)...\n', ...
            numel(signalTypes), opt.WindowSize);

        rawTrainFull = stackChannels(trainSignals, signalTypes); % [Ntrain_full x L x C]
        rawTestFull  = stackChannels(testSignals,  signalTypes); % [Ntest x L x C]

        % Per-channel z-score stats, fit on the TRAIN split only (no
        % validation or test data contributes to rawMu/rawSigma).
        rawTrainForStats = rawTrainFull(trainIdx, :, :);
        C = numel(signalTypes);
        rawMu    = zeros(1, C);
        rawSigma = ones(1, C);
        for c = 1:C
            chanData = rawTrainForStats(:, :, c);
            rawMu(c)    = mean(chanData(:));
            rawSigma(c) = std(chanData(:));
            if rawSigma(c) == 0
                rawSigma(c) = 1;
            end
        end
        pp.rawMu    = rawMu;
        pp.rawSigma = rawSigma;

        pp.X_train_raw = zscoreApplyRawWindows(rawTrainFull(trainIdx, :, :), rawMu, rawSigma);
        pp.X_val_raw   = zscoreApplyRawWindows(rawTrainFull(valIdx,   :, :), rawMu, rawSigma);
        pp.X_test_raw  = zscoreApplyRawWindows(rawTestFull,                  rawMu, rawSigma);

        fprintf('DL branch (raw IMU): Train %d | Val %d | Test %d sequences, each [%d channels x %d steps]\n', ...
            numel(pp.X_train_raw), numel(pp.X_val_raw), numel(pp.X_test_raw), C, opt.WindowSize);
    else
        warning(['preprocessData:noRawSignals', ...
                 'Raw Inertial Signals not found under the dataset folder - the DL ' ...
                 'models (CNN/LSTM/CNN-LSTM) CANNOT be trained on proper temporal ' ...
                 'data. Verify data/UCI_HAR_Dataset/{train,test}/Inertial Signals/*.txt ' ...
                 'exist. The ML branch (SVM/RF/Boosting) is unaffected.']);
        pp.X_train_raw = {};
        pp.X_val_raw   = {};
        pp.X_test_raw  = {};
        pp.rawMu    = [];
        pp.rawSigma = [];
    end

    pp.trainSignals = trainSignals;  % filtered, full-length (kept for plotting/inspection)
    pp.testSignals  = testSignals;

    fprintf('Preprocessing complete.\n');
end

% NOTE: butterLowpassFilter is implemented once, in
% utils/butterLowpassFilter.m, and reused here AND at inference time
% (prepareMATLABMobileData.m) so training-time and inference-time
% filtering can never drift apart.

% =====================================================================
function stacked = stackChannels(signalStruct, signalTypes)
%STACKCHANNELS Combine per-channel [N x L] matrices into one [N x L x C]
%numeric array, C = numel(signalTypes), preserving the given channel order.
    C = numel(signalTypes);
    ref = signalStruct.(signalTypes{1});
    [N, L] = size(ref);
    stacked = zeros(N, L, C);
    for c = 1:C
        stacked(:, :, c) = signalStruct.(signalTypes{c});
    end
end

% NOTE: per-sample normalization + cell-array packing for the DL branch
% is implemented once, in utils/zscoreApplyRawWindows.m, and reused here
% AND at inference time (predictActivity.m / prepareMATLABMobileData.m)
% so training-time and inference-time preprocessing can never drift apart.
