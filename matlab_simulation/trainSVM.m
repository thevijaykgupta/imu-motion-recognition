function model = trainSVM(X_train, y_train, varargin)
%TRAINSVM Train a multi-class SVM classifier (RBF kernel) on the 561-d
%normalized engineered-feature ML branch.
%
%   model = TRAINSVM(X_train, y_train) trains a one-vs-one RBF-kernel
%   SVM ensemble via fitcecoc (MATLAB's multi-class SVM front end, since
%   fitcsvm is binary-only).
%
%   NOT MODIFIED from the original working implementation - preserved
%   as-is per audit (this branch already trained successfully).
%
%   Name-Value options:
%       'C'          (100)   - box constraint
%       'KernelScale' ('auto') - kernel scale for the RBF kernel
%
%   Returns a trained ClassificationECOC model object.
%
%   Author: Human Motion Recognition Using IMUs project

    p = inputParser;
    addParameter(p, 'C', 100, @isnumeric);
    addParameter(p, 'KernelScale', 'auto');
    parse(p, varargin{:});
    opt = p.Results;

    fprintf('Training SVM (RBF kernel, C=%.1f)...\n', opt.C);
    t0 = tic;

    template = templateSVM( ...
        'KernelFunction', 'gaussian', ...
        'BoxConstraint', opt.C, ...
        'KernelScale', opt.KernelScale, ...
        'Standardize', false); % data is already normalized upstream

    % Train multi-class SVM with FitPosterior enabled to generate genuine calibrated probabilities
    model = fitcecoc(X_train, y_train, 'Learners', template, ...
        'Coding', 'onevsone', 'FitPosterior', true);

    fprintf('  SVM trained in %.1f s\n', toc(t0));
end
