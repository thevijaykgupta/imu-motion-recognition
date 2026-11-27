function [windows, meta] = prepareMATLABMobileData(source, cfg, varargin)
%PREPAREMATLABMOBILEDATA Convert a MATLAB Mobile sensor recording into the
%raw [windowLength x numChannels] window format the trained DL models
%(CNN/LSTM/CNN-LSTM) expect, ready for preprocessAndPredict.m.
%
%   ================================================================
%   SCOPE - READ THIS FIRST
%   ================================================================
%   This adapter supports the DEEP LEARNING branch ONLY (CNN, LSTM,
%   CNN-LSTM), because those models consume raw 9-channel IMU windows,
%   which this function CAN reconstruct from a smartphone's raw
%   accelerometer + gyroscope stream.
%
%   The ML branch (SVM/Random Forest/Boosting) was trained on the UCI HAR
%   dataset's official 561-dimensional engineered feature space, which is
%   computed from a large, specific recipe (time + frequency-domain
%   statistics, FFT-based features, autocorrelation, signal-magnitude-area,
%   angle-between-vectors, etc. - see the original UCI HAR
%   features_info.txt). That recipe is NOT reproduced in this project
%   (featureEngineering.m/extractFeaturesFromDataset.m are a much simpler
%   13-feature fallback - see the scope note in featureEngineering.m).
%   Feeding this adapter's output to the ML models is therefore NOT
%   supported and preprocessAndPredict.m will raise a clear dimension-
%   mismatch error rather than silently mispredicting. Re-deriving the
%   full 561-feature recipe for custom data is future work, deliberately
%   out of scope here to avoid overengineering a Bachelor's/Master's
%   project (see PROJECT_STATUS.md).
%
%   ================================================================
%   VERIFIED MATLAB MOBILE EXPORT FORMAT (checked against MathWorks docs,
%   not invented - see FINAL_RESULTS.md "Sources"):
%   ================================================================
%   MATLAB Mobile's Sensor Log feature exports a .zip file. On the
%   computer, MATLAB's own readMobileSensorData(zipFile) reads it into a
%   struct `s` where s.Acceleration and s.AngularVelocity are TIMETABLES
%   (acceleration in m/s^2, angular velocity in rad/s; other fields such
%   as s.MagneticField/s.Orientation/s.Position may also be present).
%   MathWorks' documentation for this function does not publish the exact
%   inner per-axis variable names, so this function DETECTS them instead
%   of guessing: it looks for timetable/table variables matching common
%   X/Y/Z naming patterns and FAILS LOUDLY with the actual detected
%   variable names if none match, rather than silently mis-mapping axes.
%   If your export uses different names, pass 'AccelVars'/'GyroVars'
%   explicitly (see Name-Value options below).
%
%   Alternatively, if streaming live via a mobiledev object `m`, use
%   MATLAB's own accellog(m) / angvellog(m), which each return an
%   [N x 3] array (m/s^2 / rad/s respectively) plus timestamps - pass
%   these directly via the 'Accel'/'Gyro'/'Timestamps' options.
%
%   ================================================================
%   USAGE
%   ================================================================
%   [windows, meta] = PREPAREMATLABMOBILEDATA(source, cfg)
%
%   source : one of
%       - path (char/string) to a MATLAB Mobile sensorlog_*.zip file
%         (requires readMobileSensorData to be available - Sensor Log and
%         Streaming / IO Toolbox family)
%       - a struct already returned by readMobileSensorData (fields
%         Acceleration, AngularVelocity as timetables)
%       - [] / omitted, if 'Accel' and 'Gyro' are supplied directly via
%         Name-Value options instead
%   cfg    : struct from getConfig.m (uses SamplingFrequency, WindowLength,
%            WindowOverlap, FilterCutoff, FilterOrder, GravityCutoff,
%            SignalChannels)
%
%   Name-Value options:
%       'Accel'      ([])  - [N x 3] raw accelerometer matrix (m/s^2),
%                             overrides `source`
%       'Gyro'       ([])  - [N x 3] raw gyroscope matrix (rad/s),
%                             overrides `source`
%       'Timestamps' ([])  - Nx1 datetime/duration/seconds vector aligned
%                             with Accel/Gyro (used to resample to
%                             cfg.SamplingFrequency if the native rate
%                             differs); if omitted, uniform sampling at
%                             cfg.SamplingFrequency is assumed
%       'AccelVars'  ({})  - explicit 3-element cellstr of the
%                             Acceleration timetable's X/Y/Z variable names,
%                             overrides auto-detection
%       'GyroVars'   ({})  - explicit 3-element cellstr of the
%                             AngularVelocity timetable's X/Y/Z variable
%                             names, overrides auto-detection
%       'AccelUnits' ('m/s^2') - units of the accelerometer input; MATLAB
%                             Mobile reports m/s^2, which is converted to g
%                             (the UCI HAR training unit). Use 'g' if the
%                             input is already in g.
%       'PreprocessingParams' ([]) - if supplied, windows are also
%                             normalized (via utils/zscoreApplyRawWindows.m)
%                             using its rawMu/rawSigma, ready to feed
%                             straight into predictActivity.m; if omitted,
%                             `windows` is returned RAW (unnormalized) and
%                             the caller should use preprocessAndPredict.m
%                             per window instead
%
%   OUTPUTS
%       windows : [numWindows x windowLength x 9] raw or normalized array
%                 (channel order = cfg.SignalChannels), OR an Nx1 cell
%                 array of [9 x windowLength] sequences if
%                 'PreprocessingParams' was supplied
%       meta    : struct with windowStartTimes, samplingFrequency actually
%                 used, and the channel order
%
%   ================================================================
%   REAL-TIME STATUS
%   ================================================================
%   This function processes a completed recording (batch), not a live
%   stream. Real-time inference ready / integration pending: wiring this
%   into a live mobiledev buffer (accelerationSensitivity/AvailableAccelerationData
%   callbacks feeding a rolling window into preprocessAndPredict.m) has
%   NOT been implemented or tested in this environment and should not be
%   assumed to work until you build and test it against a live device.
%
%   Author: Human Motion Recognition Using IMUs project

    if nargin < 2 || isempty(cfg)
        cfg = getConfig();
    end

    p = inputParser;
    addParameter(p, 'Accel', [], @isnumeric);
    addParameter(p, 'Gyro', [], @isnumeric);
    addParameter(p, 'Timestamps', []);
    addParameter(p, 'AccelVars', {}, @iscell);
    addParameter(p, 'GyroVars', {}, @iscell);
    addParameter(p, 'PreprocessingParams', []);
    addParameter(p, 'AccelUnits', 'm/s^2', @(s) any(strcmpi(s, {'m/s^2', 'g'})));
    parse(p, varargin{:});
    opt = p.Results;

    %% --- Resolve accel/gyro raw [N x 3] matrices ------------------------
    [accel, gyro, fsNative] = resolveAccelGyro(source, opt, cfg);

    %% --- Unit conversion -------------------------------------------------
    % UCI HAR total_acc/body_acc are in standard-gravity units (g) and the
    % gyroscope in rad/s. MATLAB Mobile reports acceleration in m/s^2, so
    % convert to g before windowing, otherwise the inputs would be ~9.8x
    % larger than anything the models saw during training.
    if strcmpi(opt.AccelUnits, 'm/s^2')
        accel = accel / 9.80665;
    end

    %% --- Resample to cfg.SamplingFrequency if needed --------------------
    if ~isempty(fsNative) && abs(fsNative - cfg.SamplingFrequency) > 1e-6
        fprintf('Resampling MATLAB Mobile data from %.2f Hz to %.2f Hz...\n', ...
            fsNative, cfg.SamplingFrequency);
        accel = resampleUniform(accel, fsNative, cfg.SamplingFrequency);
        gyro  = resampleUniform(gyro,  fsNative, cfg.SamplingFrequency);
    end

    N = min(size(accel, 1), size(gyro, 1));
    accel = accel(1:N, :);
    gyro  = gyro(1:N, :);

    %% --- Gravity / body-acceleration separation (mirrors UCI HAR's own
    %  total_acc vs body_acc derivation) ----------------------------------
    totalAcc = accel;  % raw accelerometer already includes gravity
    gravity = zeros(size(totalAcc));
    for axis = 1:3
        gravity(:, axis) = butterLowpassFilter(totalAcc(:, axis)', cfg.GravityCutoff, ...
            cfg.SamplingFrequency, 3)';
    end
    bodyAcc = totalAcc - gravity;
    bodyGyro = gyro;

    fullStream = [totalAcc, bodyAcc, bodyGyro];  % [N x 9], matches cfg.SignalChannels order

    %% --- Sliding-window segmentation -------------------------------------
    L = cfg.WindowLength;
    step = max(round(L * (1 - cfg.WindowOverlap)), 1);
    starts = 1:step:(N - L + 1);
    if isempty(starts)
        error('prepareMATLABMobileData:tooShort', ...
            ['Recording has only %d samples at %.1f Hz, shorter than one ' ...
             '%d-sample window. Record at least %.1f seconds.'], ...
             N, cfg.SamplingFrequency, L, L / cfg.SamplingFrequency);
    end

    numWindows = numel(starts);
    rawArray = zeros(numWindows, L, 9);
    windowStartTimes = starts(:);
    for w = 1:numWindows
        s = starts(w);
        segment = fullStream(s:s+L-1, :);  % [L x 9]
        % Apply the SAME per-window Butterworth smoothing as training
        segment = butterLowpassFilter(segment', cfg.FilterCutoff, cfg.SamplingFrequency, cfg.FilterOrder)';
        rawArray(w, :, :) = segment;
    end

    meta = struct();
    meta.windowStartTimes = windowStartTimes;
    meta.samplingFrequency = cfg.SamplingFrequency;
    meta.channelOrder = cfg.SignalChannels;
    meta.numWindows = numWindows;

    if ~isempty(opt.PreprocessingParams)
        pp2 = opt.PreprocessingParams;
        windows = zscoreApplyRawWindows(rawArray, pp2.rawMu, pp2.rawSigma);
        fprintf('Prepared %d normalized DL-ready window(s) from MATLAB Mobile data.\n', numWindows);
    else
        windows = rawArray;
        fprintf(['Prepared %d RAW (unnormalized, already low-pass filtered) window(s) from MATLAB Mobile data. ' ...
                 'Call preprocessAndPredict(model, name, squeeze(windows(k,:,:)), params, ''ApplyFilter'', false) ' ...
                 'per window, or pass PreprocessingParams to this function to get normalized output directly.\n'], numWindows);
    end
end

% =====================================================================
function [accel, gyro, fsNative] = resolveAccelGyro(source, opt, cfg)
    fsNative = cfg.SamplingFrequency;  % assume uniform at target rate unless we learn otherwise

    if ~isempty(opt.Accel) && ~isempty(opt.Gyro)
        accel = opt.Accel;
        gyro  = opt.Gyro;
        if ~isempty(opt.Timestamps)
            fsNative = inferSamplingRate(opt.Timestamps);
        end
        return;
    end

    if isempty(source)
        error('prepareMATLABMobileData:noSource', ...
            'Provide either `source` (a MATLAB Mobile export) or the ''Accel''/''Gyro'' Name-Value options.');
    end

    s = source;
    if ischar(source) || isstring(source)
        if ~(exist('readMobileSensorData', 'file') == 2 || exist('readMobileSensorData', 'file') == 6)
            error('prepareMATLABMobileData:readerMissing', ...
                ['readMobileSensorData is not available on this MATLAB installation. ' ...
                 'Install/enable the toolbox that provides it, or load the export yourself ' ...
                 'and pass the resulting struct as `source`, or pass raw ''Accel''/''Gyro'' matrices directly.']);
        end
        fprintf('Reading MATLAB Mobile export: %s\n', source);
        s = readMobileSensorData(source);
    end

    if ~isstruct(s) || ~isfield(s, 'Acceleration') || ~isfield(s, 'AngularVelocity')
        error('prepareMATLABMobileData:unexpectedFormat', ...
            ['Expected a struct with ''Acceleration'' and ''AngularVelocity'' timetable fields ' ...
             '(the readMobileSensorData output format), but got: %s. Pass ''Accel''/''Gyro'' ' ...
             'matrices directly instead if your export differs.'], class(s));
    end

    [accel, accFs] = extractXYZ(s.Acceleration, opt.AccelVars, 'Acceleration');
    [gyro,  gyrFs] = extractXYZ(s.AngularVelocity, opt.GyroVars, 'AngularVelocity');
    if ~isempty(accFs)
        fsNative = accFs;
    elseif ~isempty(gyrFs)
        fsNative = gyrFs;
    end
end

% =====================================================================
function [xyz, fsNative] = extractXYZ(tt, explicitVars, fieldLabel)
    fsNative = [];
    varNames = {};
    if istimetable(tt) || istable(tt)
        varNames = tt.Properties.VariableNames;
    end

    if ~isempty(explicitVars)
        useVars = explicitVars;
    else
        candidates = {{'X','Y','Z'}, {'x','y','z'}, ...
                      {'Acceleration_X','Acceleration_Y','Acceleration_Z'}, ...
                      {'AngularVelocity_X','AngularVelocity_Y','AngularVelocity_Z'}};
        useVars = {};
        for i = 1:numel(candidates)
            if all(ismember(candidates{i}, varNames))
                useVars = candidates{i};
                break;
            end
        end
        if isempty(useVars)
            % Fall back to first 3 numeric variables, but only if exactly
            % 3+ are present - otherwise refuse rather than guess.
            error('prepareMATLABMobileData:columnsNotFound', ...
                ['Could not auto-detect X/Y/Z columns in the %s timetable. ' ...
                 'Actual variable names found: {%s}. Pass the ''AccelVars''/''GyroVars'' ' ...
                 'Name-Value option with the exact 3 variable names for this field, ' ...
                 'e.g. prepareMATLABMobileData(source, cfg, ''AccelVars'', {''vx'',''vy'',''vz''}).'], ...
                 fieldLabel, strjoin(varNames, ', '));
        end
    end

    xyz = [tt.(useVars{1}), tt.(useVars{2}), tt.(useVars{3})];
    if istimetable(tt)
        t = tt.Properties.RowTimes;
        if numel(t) > 1
            dt = seconds(diff(t(1:min(50,numel(t)))));
            fsNative = 1 / median(dt);
        end
    end
end

% =====================================================================
function fs = inferSamplingRate(timestamps)
    if isdatetime(timestamps) || isduration(timestamps)
        dt = seconds(diff(timestamps(1:min(50, numel(timestamps)))));
    else
        dt = diff(timestamps(1:min(50, numel(timestamps))));
    end
    fs = 1 / median(dt);
end

% =====================================================================
function y = resampleUniform(x, fsIn, fsOut)
%RESAMPLEUNIFORM Simple linear-interpolation resampler (per column),
%adequate for smartphone IMU streams; avoids requiring the Signal
%Processing Toolbox's resample() ratio restrictions.
    n = size(x, 1);
    tIn  = (0:n-1) / fsIn;
    tOut = 0:(1/fsOut):tIn(end);
    y = zeros(numel(tOut), size(x, 2));
    for c = 1:size(x, 2)
        y(:, c) = interp1(tIn, x(:, c), tOut, 'linear', 'extrap');
    end
end
