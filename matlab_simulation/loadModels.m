function [models, preprocessingParams] = loadModels(modelsDir, modelNames)
%LOADMODELS Load previously-saved trained models AND their preprocessing
%parameters back into memory.
%
%   models = LOADMODELS(modelsDir) loads every '*_model.mat' file found
%   in modelsDir.
%
%   models = LOADMODELS(modelsDir, modelNames) loads only the named
%   models, e.g. loadModels('./models', {'cnn_lstm', 'svm'})
%
%   [models, preprocessingParams] = LOADMODELS(...) also returns the
%   struct saved by saveModels.m in preprocessing_params.mat (mu/sigma,
%   rawMu/rawSigma, window params, class labels) if present.
%
%   Author: Human Motion Recognition Using IMUs project

    if nargin < 1 || isempty(modelsDir)
        modelsDir = fullfile(pwd, 'models');
    end
    assert(isfolder(modelsDir), 'Models directory not found: %s', modelsDir);

    if nargin < 2 || isempty(modelNames)
        files = dir(fullfile(modelsDir, '*_model.mat'));
        modelNames = erase({files.name}, '_model.mat');
    end

    models = struct();
    for i = 1:numel(modelNames)
        name = modelNames{i};
        matFile = fullfile(modelsDir, [name '_model.mat']);
        if ~isfile(matFile)
            warning('Model file not found, skipping: %s', matFile);
            continue;
        end
        s = load(matFile, 'model');
        models.(name) = s.model;
        fprintf('  Loaded %s from %s\n', name, matFile);
    end
    fprintf('Loaded %d model(s) from %s\n', numel(fieldnames(models)), modelsDir);

    preprocessingParams = struct();
    paramsFile = fullfile(modelsDir, 'preprocessing_params.mat');
    if isfile(paramsFile)
        s = load(paramsFile, 'preprocessingParams');
        preprocessingParams = s.preprocessingParams;
        fprintf('  Loaded preprocessing_params from %s\n', paramsFile);
    else
        warning('loadModels:noParams', 'preprocessing_params.mat not found in %s - inference on new data will not match training preprocessing.', modelsDir);
    end
end
