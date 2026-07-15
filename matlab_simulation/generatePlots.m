function generatePlots(results, pp, activityLabels, resultsDir, dlInfos)
%GENERATEPLOTS Generate the full required evaluation visualization suite
%and save every figure under resultsDir/figures/.
%
%   GENERATEPLOTS(results, pp, activityLabels, resultsDir, dlInfos)
%
%   results     : struct from evaluateModels.m (one sub-struct per model)
%   pp          : struct from preprocessData.m (used for class distribution)
%   activityLabels : cellstr of the 6 activity names, in label-index order
%   resultsDir  : root results/ directory (figures go in resultsDir/figures)
%   dlInfos     : (optional) struct with fields matching any DL model
%                 names in `results` (e.g. dlInfos.cnn, dlInfos.lstm,
%                 dlInfos.cnn_lstm), each the `info` struct returned by
%                 trainNetwork - used to plot training/validation
%                 accuracy & loss curves. Models with no entry (or that
%                 failed to train) are simply skipped for this plot - no
%                 curve is fabricated.
%
%   Generates:
%       figures/<model>_confusion_matrix.png   (one per model, real class names)
%       figures/confusion_matrices_grid.png     (all models, one figure)
%       figures/accuracy_comparison.png
%       figures/class_distribution.png
%       figures/training_curves/<model>_training_curves.png (DL models only)
%
%   Author: Human Motion Recognition Using IMUs project

    if nargin < 4 || isempty(resultsDir)
        resultsDir = fullfile(pwd, 'results');
    end
    if nargin < 5
        dlInfos = struct();
    end

    figuresDir = fullfile(resultsDir, 'figures');
    curvesDir  = fullfile(figuresDir, 'training_curves');
    if ~isfolder(figuresDir), mkdir(figuresDir); end
    if ~isfolder(curvesDir),  mkdir(curvesDir);  end

    modelNames = fieldnames(results);
    if isempty(modelNames)
        warning('generatePlots:noResults', 'No evaluated models - nothing to plot.');
        return;
    end

    % Canonical display name / filename-slug map. Falls back to the raw
    % field name for any model not explicitly listed here.
    displayMap = containers.Map( ...
        {'svm', 'rf', 'boosting', 'xgb', 'cnn', 'lstm', 'cnn_lstm', 'cnnlstm'}, ...
        {'SVM', 'Random Forest', 'Multi-class Boosting Ensemble', 'Multi-class Boosting Ensemble', ...
         '1D CNN', 'LSTM', 'CNN-LSTM', 'CNN-LSTM'});
    slugMap = containers.Map( ...
        {'svm', 'rf', 'boosting', 'xgb', 'cnn', 'lstm', 'cnn_lstm', 'cnnlstm'}, ...
        {'svm', 'rf', 'boosting', 'boosting', 'cnn', 'lstm', 'cnnlstm', 'cnnlstm'});

    %% --- Individual confusion matrices (one PNG per model, real class names) ---
    for i = 1:numel(modelNames)
        name = modelNames{i};
        r = results.(name);
        dispName = getOrDefault(displayMap, name, strrep(name, '_', '-'));
        slug = getOrDefault(slugMap, name, name);

        fig = figure('Name', [dispName ' Confusion Matrix'], 'Position', [50 50 700 600], 'Visible', 'off');
        plotSingleConfusionMatrix(r.confusionMat, activityLabels, ...
            sprintf('%s - Confusion Matrix (Acc: %.2f%%)', dispName, r.accuracy * 100));
        outFile = fullfile(figuresDir, [slug '_confusion_matrix.png']);
        saveas(fig, outFile);
        close(fig);
        fprintf('  Saved %s\n', outFile);
    end

    %% --- Combined confusion-matrix grid (quick overview) ------------------
    nModels = numel(modelNames);
    nCols = ceil(sqrt(nModels));
    nRows = ceil(nModels / nCols);
    fig1 = figure('Name', 'Confusion Matrices - All Models', 'Position', [50 50 1400 900], 'Visible', 'off');
    for i = 1:nModels
        subplot(nRows, nCols, i);
        name = modelNames{i};
        r = results.(name);
        dispName = getOrDefault(displayMap, name, strrep(name, '_', '-'));
        cmNorm = r.confusionMat ./ max(sum(r.confusionMat, 2), 1);
        imagesc(cmNorm);
        colormap(gca, 'parula');
        colorbar;
        title(sprintf('%s (%.2f%%)', dispName, r.accuracy * 100), 'Interpreter', 'none');
        set(gca, 'XTick', 1:numel(activityLabels), 'XTickLabel', activityLabels, ...
                 'YTick', 1:numel(activityLabels), 'YTickLabel', activityLabels, ...
                 'XTickLabelRotation', 45, 'FontSize', 7);
        xlabel('Predicted'); ylabel('True');
    end
    sgtitle('Confusion Matrices - All Models');
    saveas(fig1, fullfile(figuresDir, 'confusion_matrices_grid.png'));
    close(fig1);
    fprintf('  Saved %s\n', fullfile(figuresDir, 'confusion_matrices_grid.png'));

    %% --- Model accuracy/F1 comparison bar chart ----------------------------
    accs = zeros(nModels, 1);
    f1s  = zeros(nModels, 1);
    labels = cell(nModels, 1);
    for i = 1:nModels
        accs(i) = results.(modelNames{i}).accuracy;
        f1s(i)  = results.(modelNames{i}).f1;
        labels{i} = getOrDefault(displayMap, modelNames{i}, strrep(modelNames{i}, '_', '-'));
    end

    fig2 = figure('Name', 'Model Accuracy Comparison', 'Position', [50 50 950 550], 'Visible', 'off');
    barData = [accs, f1s];
    b = bar(barData, 'grouped');
    b(1).FaceColor = [0.2 0.4 0.8];
    b(2).FaceColor = [0.9 0.5 0.2];
    set(gca, 'XTickLabel', labels, 'XTickLabelRotation', 20);
    ylabel('Score');
    ylim([0 1]);
    legend({'Accuracy', 'Macro F1-Score'}, 'Location', 'southoutside', 'Orientation', 'horizontal');
    title('Model Accuracy Comparison (measured on the official UCI HAR test set)');
    grid on;
    saveas(fig2, fullfile(figuresDir, 'accuracy_comparison.png'));
    close(fig2);
    fprintf('  Saved %s\n', fullfile(figuresDir, 'accuracy_comparison.png'));

    %% --- Class distribution (train/val/test balance) -----------------------
    fig3 = figure('Name', 'Class Distribution', 'Position', [50 50 900 500], 'Visible', 'off');
    edges = 0.5:1:(numel(activityLabels) + 0.5);
    trainCounts = histcounts(pp.y_train, edges);
    valCounts   = histcounts(pp.y_val,   edges);
    testCounts  = histcounts(pp.y_test,  edges);
    bar([trainCounts; valCounts; testCounts]', 'grouped');
    set(gca, 'XTickLabel', activityLabels, 'XTickLabelRotation', 25);
    ylabel('Sample Count');
    legend({'Train', 'Validation', 'Test'}, 'Location', 'best');
    title('Class Distribution (Train / Validation / Test)');
    grid on;
    saveas(fig3, fullfile(figuresDir, 'class_distribution.png'));
    close(fig3);
    fprintf('  Saved %s\n', fullfile(figuresDir, 'class_distribution.png'));

    %% --- DL training/validation accuracy + loss curves ---------------------
    dlNames = fieldnames(dlInfos);
    for i = 1:numel(dlNames)
        name = dlNames{i};
        info = dlInfos.(name);
        if isempty(info)
            continue; % model failed to train - no curve to plot, not fabricated
        end
        curves = extractTrainingCurves(info);
        if ~curves.available
            continue;
        end
        dispName = getOrDefault(displayMap, name, strrep(name, '_', '-'));
        slug = getOrDefault(slugMap, name, name);

        fig = figure('Name', [dispName ' Training Curves'], 'Position', [50 50 1100 450], 'Visible', 'off');

        subplot(1,2,1);
        plot(curves.iteration, curves.trainAcc, '-', 'LineWidth', 1.3); hold on;
        if any(~isnan(curves.valAcc))
            plot(curves.iteration, curves.valAcc, '-o', 'MarkerSize', 3, 'LineWidth', 1.3);
        end
        xlabel('Iteration'); ylabel('Accuracy (%)');
        title([dispName ': Training vs Validation Accuracy']);
        legend({'Training', 'Validation'}, 'Location', 'southeast');
        grid on;

        subplot(1,2,2);
        plot(curves.iteration, curves.trainLoss, '-', 'LineWidth', 1.3); hold on;
        if any(~isnan(curves.valLoss))
            plot(curves.iteration, curves.valLoss, '-o', 'MarkerSize', 3, 'LineWidth', 1.3);
        end
        xlabel('Iteration'); ylabel('Loss');
        title([dispName ': Training vs Validation Loss']);
        legend({'Training', 'Validation'}, 'Location', 'northeast');
        grid on;

        outFile = fullfile(curvesDir, [slug '_training_curves.png']);
        saveas(fig, outFile);
        close(fig);
        fprintf('  Saved %s\n', outFile);
    end

    fprintf('All plots generated in %s\n', figuresDir);
end

% =====================================================================
function plotSingleConfusionMatrix(cm, activityLabels, titleStr)
    cmNorm = cm ./ max(sum(cm, 2), 1);
    imagesc(cmNorm);
    colormap(gca, 'parula');
    colorbar;
    title(titleStr, 'Interpreter', 'none');
    set(gca, 'XTick', 1:numel(activityLabels), 'XTickLabel', activityLabels, ...
             'YTick', 1:numel(activityLabels), 'YTickLabel', activityLabels, ...
             'XTickLabelRotation', 45, 'FontSize', 8);
    xlabel('Predicted'); ylabel('True');
    for r = 1:size(cm,1)
        for c = 1:size(cm,2)
            text(c, r, num2str(cm(r,c)), 'HorizontalAlignment', 'center', ...
                'Color', 'k', 'FontSize', 8);
        end
    end
end

% =====================================================================
function v = getOrDefault(m, k, default)
    if isKey(m, k)
        v = m(k);
    else
        v = default;
    end
end
