%% ADVANCED IMU SENSOR SIMULATION
% Advanced Project Variation: generates SYNTHETIC accelerometer/gyroscope
% windows for three motion scenarios (WALKING, STANDING, LAYING), passes them
% through the exact inference preprocessing (preprocessAndPredict.m) and the
% trained DL models, and reports how often each scenario is recognized.
%
% Signal model (matches the UCI HAR device frame and units):
%   * Acceleration in g (standard gravity), gyroscope in rad/s - the same
%     units as the UCI HAR Inertial Signals the models were trained on.
%   * Gravity direction per posture taken from the UCI HAR training set
%     class means of total_acc (upright: ~[+1, -0.2, -0.05] g on x/y/z;
%     laying: ~[0.07, 0.65, 0.56] g), i.e. device x-axis ~ body vertical.
%   * Walking adds periodic vertical/lateral acceleration at a random
%     cadence of 1.6-2.0 steps/s and correlated angular velocity.
%   * Sensor errors: per-window constant bias + white Gaussian noise. If
%     imuSensor (Navigation / Sensor Fusion Toolbox) is installed, its
%     accelerometer/gyroscope noise model is used to generate the noise
%     instead; otherwise a parametric bias+noise model is used.
%   * body_acc channels = total_acc minus a 0.3 Hz low-pass gravity
%     estimate (same separation used by prepareMATLABMobileData.m).
%
% This is a synthetic sanity/robustness check, NOT a substitute for real
% sensor data. Results are reported as measured, whatever they are.
%
% Usage:
%   simResults = simulateAdvancedIMU();                 % all saved DL models
%   simResults = simulateAdvancedIMU(model, params, 'lstm', 20);
%
% Author: Human Motion Recognition Using IMUs project

function simResults = simulateAdvancedIMU(model, params, modelName, numTrials)
    fprintf('=================================================================\n');
    fprintf('  ADVANCED IMU SENSOR SIMULATION (Optional Variation)\n');
    fprintf('=================================================================\n');

    baseDir = fileparts(mfilename('fullpath'));
    if nargin < 4 || isempty(numTrials), numTrials = 20; end

    % ---- No model supplied: evaluate every saved DL model and save results ----
    if nargin < 1 || isempty(model)
        modelsDir = fullfile(baseDir, 'models');
        dlNames = {'cnn', 'lstm', 'cnn_lstm'};
        present = dlNames(cellfun(@(n) isfile(fullfile(modelsDir, [n '_model.mat'])), dlNames));
        if isempty(present)
            error('simulateAdvancedIMU:noModels', 'No saved DL models in %s - run main.m first.', modelsDir);
        end
        [models, params] = loadModels(modelsDir, present);
        simResults = struct();
        outDir = fullfile(baseDir, 'results', 'simulation');
        if ~isfolder(outDir), mkdir(outDir); end
        rows = {};
        for i = 1:numel(present)
            nm = present{i};
            simResults.(nm) = simulateAdvancedIMU(models.(nm), params, nm, numTrials);
            sc = fieldnames(simResults.(nm));
            for k = 1:numel(sc)
                r = simResults.(nm).(sc{k});
                rows(end+1, :) = {nm, sc{k}, numTrials, r.recognitionRate, r.meanConfidence, r.mostCommonPrediction}; %#ok<AGROW>
            end
        end
        T = cell2table(rows, 'VariableNames', ...
            {'Model', 'Scenario', 'NumWindows', 'RecognitionRate', 'MeanConfidence', 'MostCommonPrediction'});
        writetable(T, fullfile(outDir, 'synthetic_imu_results.csv'));
        disp(T);
        fprintf('Saved %s\n', fullfile(outDir, 'synthetic_imu_results.csv'));
        return;
    end

    if nargin < 3 || isempty(modelName), modelName = 'cnn'; end
    if nargin < 2 || isempty(params)
        s = load(fullfile(baseDir, 'models', 'preprocessing_params.mat'), 'preprocessingParams');
        params = s.preprocessingParams;
    end

    fs = params.samplingFrequency;
    winLen = params.windowSize;
    t = (0:winLen-1)' / fs;
    N = winLen;

    hasImuSensor = exist('imuSensor', 'file') == 2 || exist('imuSensor', 'class') == 8;
    if hasImuSensor
        fprintf('  Noise model: imuSensor (Navigation/Sensor Fusion Toolbox)\n');
    else
        fprintf('  Noise model: parametric bias + white Gaussian noise (imuSensor not installed)\n');
    end

    % Gravity direction per posture (g), from UCI HAR training-set class means
    gUpright = [1.00, -0.18, -0.06];
    gLaying  = [0.07,  0.65,  0.56];

    scenarios = {'WALKING', 'STANDING', 'LAYING'};
    simResults = struct();
    rng(42);

    for s = 1:numel(scenarios)
        scenarioName = scenarios{s};
        preds = cell(numTrials, 1);
        confs = zeros(numTrials, 1);
        lastWindow = [];
        for trial = 1:numTrials
            switch scenarioName
                case 'WALKING'
                    f = 1.6 + 0.4 * rand();        % cadence (steps/s)
                    ph = 2 * pi * rand();
                    g = gUpright + 0.05 * randn(1, 3);
                    acc = repmat(g, N, 1) + [ ...
                        0.30 * sin(2*pi*f*t + ph) + 0.10 * sin(4*pi*f*t + ph), ...
                        0.15 * sin(pi*f*t + ph), ...
                        0.12 * cos(2*pi*f*t + ph)];
                    gyr = [0.50 * sin(pi*f*t + ph), ...
                           0.40 * cos(2*pi*f*t + ph), ...
                           0.30 * sin(pi*f*t + ph + pi/3)];
                case 'STANDING'
                    g = gUpright + 0.03 * randn(1, 3);
                    acc = repmat(g, N, 1) + 0.005 * sin(2*pi*0.3*t + 2*pi*rand());  % postural sway
                    gyr = 0.01 * sin(2*pi*0.3*t + 2*pi*rand()) .* ones(1, 3);
                case 'LAYING'
                    g = gLaying + 0.05 * randn(1, 3);
                    acc = repmat(g, N, 1);
                    gyr = zeros(N, 3);
            end

            [accNoise, gyrNoise] = sensorNoise(N, fs, hasImuSensor);
            accMeas = acc + accNoise;
            gyrMeas = gyr + gyrNoise;

            [b, a] = butter(3, 0.3 / (fs / 2), 'low');
            bodyAcc = accMeas - filtfilt(b, a, accMeas);
            rawSimWindow = [accMeas, bodyAcc, gyrMeas];   % [128 x 9], cfg.SignalChannels order

            [preds{trial}, confs(trial)] = preprocessAndPredict(model, modelName, rawSimWindow, params);
            lastWindow = rawSimWindow;
        end

        [u, ~, j] = unique(preds);
        counts = accumarray(j, 1);
        [~, iMax] = max(counts);
        r.recognitionRate = mean(strcmp(preds, scenarioName));
        r.meanConfidence = mean(confs);
        r.mostCommonPrediction = u{iMax};
        r.predictions = preds;
        r.confidences = confs;
        r.exampleWindow = lastWindow;
        r.channels = params.signalChannels;
        simResults.(scenarioName) = r;
        fprintf('  [%s] %-9s -> recognized %2d/%d (%.0f%%), most common prediction %s, mean conf %.2f\n', ...
            modelName, scenarioName, round(r.recognitionRate * numTrials), numTrials, ...
            100 * r.recognitionRate, r.mostCommonPrediction, r.meanConfidence);
    end
end

% =====================================================================
function [accNoise, gyrNoise] = sensorNoise(N, fs, hasImuSensor)
    if hasImuSensor
        imu = imuSensor('accel-gyro', 'SampleRate', fs);
        imu.Accelerometer.NoiseDensity = 0.002 * 9.80665;   % (m/s^2)/sqrt(Hz)
        imu.Accelerometer.ConstantBias = 0.01 * 9.80665 * randn(1, 3);
        imu.Gyroscope.NoiseDensity = 0.001;                  % (rad/s)/sqrt(Hz)
        imu.Gyroscope.ConstantBias = 0.005 * randn(1, 3);
        [a, w] = imu(zeros(N, 3), zeros(N, 3));
        % Keep only the error terms: remove the stationary gravity reading, convert to g
        accNoise = (a - mean(a, 1)) / 9.80665 + imu.Accelerometer.ConstantBias / 9.80665;
        gyrNoise = w;
    else
        accNoise = 0.01 * randn(1, 3) + 0.02 * randn(N, 3);   % bias + white noise (g)
        gyrNoise = 0.005 * randn(1, 3) + 0.01 * randn(N, 3);  % bias + white noise (rad/s)
    end
end
