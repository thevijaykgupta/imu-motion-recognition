function cfg = getConfig()
%GETCONFIG Central, single-source-of-truth configuration for the Human
%Motion Recognition pipeline. Change parameters HERE rather than
%hard-coding them inside individual pipeline stages, so that
%preprocessing, training and the MATLAB Mobile adapter always agree.
%
%   cfg = GETCONFIG()
%
%   Author: Human Motion Recognition Using IMUs project

    cfg = struct();

    %% --- Signal acquisition / windowing -------------------------------
    cfg.SamplingFrequency = 50;    % Hz - UCI HAR accelerometer/gyro rate
    cfg.WindowLength      = 128;   % samples/window (2.56 s at 50 Hz, matches UCI HAR framing)
    cfg.WindowOverlap     = 0.5;   % fractional overlap for sliding windows

    %% --- Filtering ------------------------------------------------------
    cfg.FilterCutoff = 5;      % Hz - low-pass smoothing cutoff for raw IMU signals
    cfg.FilterOrder  = 4;      % Butterworth filter order
    cfg.GravityCutoff = 0.3;   % Hz - separates gravity from body acceleration
                                %      (used by prepareMATLABMobileData.m to
                                %      reconstruct body_acc from raw accel,
                                %      mirroring how the UCI HAR authors derived
                                %      body_acc/total_acc from the raw signal)

    %% --- Data split -----------------------------------------------------
    cfg.ValSplit = 0.15;   % fraction of the official TRAIN set held out for validation
    cfg.Seed     = 42;     % RNG seed for reproducible splits/initializations

    %% --- Classes / channels ---------------------------------------------
    cfg.ActivityLabels = {'WALKING', 'WALKING_UPSTAIRS', 'WALKING_DOWNSTAIRS', ...
                           'SITTING', 'STANDING', 'LAYING'};

    % Order matters: this is the exact channel order the DL models are
    % trained on. prepareMATLABMobileData.m MUST reproduce this same order.
    cfg.SignalChannels = {'total_acc_x', 'total_acc_y', 'total_acc_z', ...
                           'body_acc_x',  'body_acc_y',  'body_acc_z', ...
                           'body_gyro_x', 'body_gyro_y', 'body_gyro_z'};

    %% --- Deep Learning training defaults ---------------------------------
    cfg.DL.MaxEpochs         = 40;
    cfg.DL.MiniBatchSize     = 64;
    cfg.DL.InitialLearnRate  = 1e-3;
    cfg.DL.ValidationPatience = 8;

    %% --- Machine Learning training defaults -------------------------------
    cfg.ML.SVM_C                    = 100;
    cfg.ML.SVM_KernelScale           = 'auto';
    cfg.ML.RF_NumTrees              = 200;
    cfg.ML.RF_MaxDepth              = 20;
    cfg.ML.Boost_NumLearningCycles  = 150;
    cfg.ML.Boost_MaxDepth           = 4;   % shallow weak learners - keeps AdaBoostM2 stable
    cfg.ML.Boost_LearnRate          = 0.1;

    %% --- Inference ---------------------------------------------------------
    cfg.MinConfidence = 0.6;   % below this, predictActivity returns 'UNCERTAIN'
end
