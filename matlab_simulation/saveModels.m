function saveModels(models, modelsDir, pp, cfg)
%SAVEMODELS Persist all trained models AND the preprocessing parameters
%needed to correctly preprocess new data at inference time (required for
%predictActivity.m / prepareMATLABMobileData.m to work later on
%MATLAB Mobile recordings).
%
%   SAVEMODELS(models, modelsDir, pp, cfg)
%
%   models    : struct where each field is a trained model object (or [])
%   modelsDir : output directory (created if it doesn't exist)
%   pp        : struct from preprocessData.m (supplies mu/sigma, rawMu/
%               rawSigma, signalChannels, windowSize, etc.)
%   cfg       : struct from getConfig.m (supplies ActivityLabels and all
%               other run parameters, saved for reproducibility)
%
%   Output naming:
%       svm_model.mat, rf_model.mat, boosting_model.mat,
%       cnn_model.mat, lstm_model.mat, cnn_lstm_model.mat,
%       preprocessing_params.mat   <- mu/sigma, rawMu/rawSigma, window
%                                     params, class labels, signal channel
%                                     order, RNG seed
%
%   Author: Human Motion Recognition Using IMUs project

    if nargin < 2 || isempty(modelsDir)
        modelsDir = fullfile(pwd, 'models');
    end
    if ~isfolder(modelsDir)
        mkdir(modelsDir);
    end

    modelNames = fieldnames(models);
    for i = 1:numel(modelNames)
        name = modelNames{i};
        model = models.(name); %#ok<NASGU>
        if isempty(model)
            fprintf('  Skipped %-20s (training failed - nothing to save)\n', name);
            continue;
        end
        outFile = fullfile(modelsDir, [name '_model.mat']);
        save(outFile, 'model', '-v7.3');
        info = dir(outFile);
        fprintf('  Saved %-20s -> %s (%.2f MB)\n', name, outFile, info.bytes / 1e6);
    end

    if nargin >= 3 && ~isempty(pp)
        preprocessingParams = struct();
        preprocessingParams.mu               = pp.mu;
        preprocessingParams.sigma            = pp.sigma;
        preprocessingParams.rawMu            = pp.rawMu;
        preprocessingParams.rawSigma         = pp.rawSigma;
        preprocessingParams.signalChannels   = pp.signalChannels;
        preprocessingParams.windowSize       = pp.windowSize;
        preprocessingParams.overlap          = pp.overlap;
        preprocessingParams.samplingFrequency = pp.samplingFrequency;
        preprocessingParams.filterCutoff     = pp.filterCutoff;
        preprocessingParams.filterOrder      = pp.filterOrder;
        preprocessingParams.seed             = pp.seed;
        if nargin >= 4 && ~isempty(cfg)
            preprocessingParams.activityLabels = cfg.ActivityLabels;
            preprocessingParams.gravityCutoff  = cfg.GravityCutoff;
            preprocessingParams.minConfidence  = cfg.MinConfidence;
        end

        paramsFile = fullfile(modelsDir, 'preprocessing_params.mat');
        save(paramsFile, 'preprocessingParams', '-v7.3'); %#ok<NASGU>
        fprintf('  Saved %-20s -> %s\n', 'preprocessing_params', paramsFile);
    else
        warning('saveModels:noParams', ...
            'No preprocessing struct (pp) supplied - preprocessing_params.mat NOT saved. Inference on new data will not be reproducible.');
    end

    fprintf('All models saved to %s\n', modelsDir);
end
