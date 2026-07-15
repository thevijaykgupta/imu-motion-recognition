function model = trainRandomForest(X_train, y_train, varargin)
%TRAINRANDOMFOREST Train a Random Forest classifier on the 561-d
%normalized engineered-feature ML branch.
%
%   model = TRAINRANDOMFOREST(X_train, y_train)
%
%   NOT MODIFIED from the original working implementation - preserved
%   as-is per audit (this branch already trained successfully).
%
%   Name-Value options:
%       'NumTrees'  (200)  - number of trees
%       'MaxDepth'  (20)   - approximated via MaxNumSplits
%
%   Returns a trained TreeBagger model object.
%
%   Author: Human Motion Recognition Using IMUs project

    p = inputParser;
    addParameter(p, 'NumTrees', 200, @isnumeric);
    addParameter(p, 'MaxDepth', 20, @isnumeric);
    parse(p, varargin{:});
    opt = p.Results;

    fprintf('Training Random Forest (%d trees, max depth %d)...\n', ...
        opt.NumTrees, opt.MaxDepth);
    t0 = tic;

    % TreeBagger does not expose max-depth directly; approximate depth
    % control with MaxNumSplits (2^depth - 1 upper bound on splits).
    maxSplits = 2^opt.MaxDepth - 1;

    model = TreeBagger(opt.NumTrees, X_train, y_train, ...
        'Method', 'classification', ...
        'MaxNumSplits', maxSplits, ...
        'OOBPrediction', 'on', ...
        'OOBPredictorImportance', 'on');

    fprintf('  Random Forest trained in %.1f s (OOB error: %.4f)\n', ...
        toc(t0), model.oobError('Mode', 'ensemble'));
end
