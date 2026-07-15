function curves = extractTrainingCurves(info)
%EXTRACTTRAININGCURVES Pull epoch-aligned training/validation loss and
%accuracy vectors out of the `info` struct returned by trainNetwork(),
%tolerating the different field layouts used across MATLAB releases
%(MATLAB VERSION COMPATIBILITY requirement):
%
%   - R2022b and later: info.TrainingHistory is a table with columns
%     such as Iteration, Epoch, TrainingLoss, TrainingAccuracy,
%     ValidationLoss, ValidationAccuracy.
%   - Earlier releases: info has top-level vector fields TrainingLoss,
%     TrainingAccuracy, ValidationLoss, ValidationAccuracy (one entry per
%     iteration; validation entries are NaN except at
%     ValidationFrequency boundaries).
%
%   curves = EXTRACTTRAININGCURVES(info) returns a struct:
%       iteration          - iteration index vector
%       trainLoss, trainAcc
%       valLoss, valAcc    - NaN where not evaluated that iteration
%       available          - false if no usable curve data was found
%
%   Author: Human Motion Recognition Using IMUs project

    curves = struct('iteration', [], 'trainLoss', [], 'trainAcc', [], ...
                     'valLoss', [], 'valAcc', [], 'available', false);

    if isempty(info)
        return;
    end

    if isprop(info, 'TrainingHistory') || (isstruct(info) && isfield(info, 'TrainingHistory'))
        % Newer MATLAB releases: TrainingHistory table
        th = info.TrainingHistory;
        if istable(th) && height(th) > 0
            curves.iteration = getTableCol(th, {'Iteration'});
            curves.trainLoss = getTableCol(th, {'TrainingLoss', 'Loss'});
            curves.trainAcc  = getTableCol(th, {'TrainingAccuracy', 'Accuracy'});
            curves.valLoss   = getTableCol(th, {'ValidationLoss'});
            curves.valAcc    = getTableCol(th, {'ValidationAccuracy'});
            curves.available = ~isempty(curves.trainLoss);
            return;
        end
    end

    % Older MATLAB releases: flat vector fields directly on info
    if isfield(info, 'TrainingLoss') || isprop(info, 'TrainingLoss')
        n = numel(info.TrainingLoss);
        curves.iteration = 1:n;
        curves.trainLoss = info.TrainingLoss(:)';
        curves.trainAcc  = getFieldOrNaN(info, 'TrainingAccuracy', n);
        curves.valLoss   = getFieldOrNaN(info, 'ValidationLoss', n);
        curves.valAcc    = getFieldOrNaN(info, 'ValidationAccuracy', n);
        curves.available = true;
        return;
    end

    warning('extractTrainingCurves:unrecognizedFormat', ...
        ['Could not find recognized training-history fields on this trainNetwork ' ...
         'info output for this MATLAB release - training curve plots will be skipped ' ...
         'for this model. (No numbers were fabricated; the plot is simply omitted.)']);
end

% =====================================================================
function col = getTableCol(tbl, candidateNames)
    col = [];
    for i = 1:numel(candidateNames)
        if ismember(candidateNames{i}, tbl.Properties.VariableNames)
            col = tbl.(candidateNames{i})';
            return;
        end
    end
end

% =====================================================================
function v = getFieldOrNaN(s, fieldName, n)
    if isfield(s, fieldName) && ~isempty(s.(fieldName))
        v = s.(fieldName)(:)';
    else
        v = nan(1, n);
    end
end
