function model = trainXGBoostEquivalent(X_train, y_train, varargin)
%TRAINXGBOOSTEQUIVALENT Train a multi-class boosted decision-tree
%ensemble - the MATLAB-native equivalent of a Python XGBoost classifier.
%
%   MATLAB's Statistics and Machine Learning Toolbox does not ship
%   XGBoost. This model is therefore accurately labelled a
%   "Multi-class Boosting Ensemble", not "XGBoost".
%
%   FIX: this file previously used fitcensemble's 'LogitBoost' method.
%   LogitBoost (like GentleBoost) is a BINARY-classification-only
%   aggregation method in MATLAB; it is not valid for this 6-class HAR
%   problem and is the root cause of the earlier training failure. It has
%   been replaced with 'AdaBoostM2', fitcensemble's dedicated multi-class
%   boosting algorithm (Freund & Schapire's multi-class extension of
%   AdaBoost) - the correct, stable, MATLAB-native choice for >2 classes.
%
%   Weak-learner depth is kept shallow (MaxDepth ~4) deliberately:
%   AdaBoostM2 requires each weak learner's pseudo-loss to stay below the
%   0.5 "no better than chance" threshold or boosting halts early. Very
%   deep trees tend to fit the training data almost perfectly within the
%   first few rounds, which destabilizes the boosting weight update and
%   often triggers exactly this early-stop condition; shallow trees keep
%   every round genuinely "weak" and the ensemble converges smoothly
%   across all NumLearningCycles rounds.
%
%   model = TRAINXGBOOSTEQUIVALENT(X_train, y_train)
%
%   Name-Value options:
%       'NumLearningCycles' (150) - boosting rounds (~ n_estimators)
%       'MaxDepth'          (4)   - weak-learner tree depth
%       'LearnRate'         (0.1) - shrinkage (~ learning_rate)
%
%   Returns a trained ClassificationEnsemble model object. If AdaBoostM2
%   still stops before NumLearningCycles rounds (model.Trained will have
%   fewer than NumLearningCycles entries), the model IS a valid trained
%   classifier - it simply used fewer learners - and this is reported,
%   never silently hidden or replaced with fabricated results.
%
%   Author: Human Motion Recognition Using IMUs project

    p = inputParser;
    addParameter(p, 'NumLearningCycles', 150, @isnumeric);
    addParameter(p, 'MaxDepth', 4, @isnumeric);
    addParameter(p, 'LearnRate', 0.1, @isnumeric);
    parse(p, varargin{:});
    opt = p.Results;

    fprintf('Training Multi-class Boosting Ensemble (AdaBoostM2, %d cycles, weak-learner depth %d)...\n', ...
        opt.NumLearningCycles, opt.MaxDepth);
    t0 = tic;

    treeTemplate = templateTree('MaxNumSplits', max(2^opt.MaxDepth - 1, 1), 'Surrogate', 'off');

    lastwarn('');  % clear so we can detect an early-stop warning below
    model = fitcensemble(X_train, y_train, ...
        'Method', 'AdaBoostM2', ...
        'NumLearningCycles', opt.NumLearningCycles, ...
        'Learners', treeTemplate, ...
        'LearnRate', opt.LearnRate);

    [warnMsg, ~] = lastwarn();
    actualCycles = numel(model.Trained);
    if actualCycles < opt.NumLearningCycles
        fprintf(['  NOTE: AdaBoostM2 stopped after %d/%d cycles ' ...
                 '(weak-learner error crossed 0.5 threshold). Valid trained ensemble. MATLAB warning: %s\n'], ...
                 actualCycles, opt.NumLearningCycles, warnMsg);
    else
        fprintf('  AdaBoostM2 successfully completed all requested %d cycles.\n', actualCycles);
    end
    fprintf('  Boosting ensemble trained in %.1f s (%d/%d learners actually fit)\n', ...
        toc(t0), actualCycles, opt.NumLearningCycles);
end
