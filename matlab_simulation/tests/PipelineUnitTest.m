classdef PipelineUnitTest < matlab.unittest.TestCase
    %PIPELINEUNITTEST Comprehensive test suite for the Human Motion Recognition pipeline.
    % Tests preprocessing data shapes, sequence orientation, normalization isolation,
    % prediction interfaces, confidence probabilities, and model dispatch.

    properties
        Config
        DatasetPath
        Dataset
        Preprocessed
    end

    methods (TestClassSetup)
        function setupPipeline(testCase)
            testCase.Config = getConfig();
            
            % Locate dataset from test folder or root
            curDir = fileparts(mfilename('fullpath'));
            candidates = { ...
                fullfile(curDir, '..', '..', 'data', 'UCI HAR Dataset'), ...
                fullfile(curDir, '..', '..', 'data', 'UCI_HAR_Dataset'), ...
                fullfile(pwd, 'data', 'UCI HAR Dataset'), ...
                fullfile(pwd, '..', 'data', 'UCI HAR Dataset'), ...
                fullfile(pwd, '..', '..', 'data', 'UCI HAR Dataset')};
            testCase.DatasetPath = '';
            for c = 1:numel(candidates)
                if isfolder(candidates{c})
                    testCase.DatasetPath = candidates{c};
                    break;
                end
            end
            
            % Load a lightweight subset or dataset
            if isfolder(testCase.DatasetPath)
                testCase.Dataset = loadDataset(testCase.DatasetPath);
                testCase.Preprocessed = preprocessData(testCase.Dataset);
            end
        end
    end

    methods (Test)
        function testPreprocessDataShapes(testCase)
            testCase.assumeNotEmpty(testCase.Preprocessed, 'Dataset must be available to test preprocessing');
            pp = testCase.Preprocessed;

            % Check ML feature shapes [N x 561]
            testCase.verifyEqual(size(pp.X_train, 2), 561, 'X_train must have 561 feature columns');
            testCase.verifyEqual(size(pp.X_val, 2), 561, 'X_val must have 561 feature columns');
            testCase.verifyEqual(size(pp.X_test, 2), 561, 'X_test must have 561 feature columns');

            % Check DL sequence shapes
            if pp.hasRawSignals
                testCase.verifyNotEmpty(pp.X_train_raw);
                firstSample = pp.X_train_raw{1};
                testCase.verifyEqual(size(firstSample, 1), 9, 'DL sequences must have 9 channels');
                testCase.verifyEqual(size(firstSample, 2), 128, 'DL sequences must have 128 time steps');
            end
        end

        function testSequenceOrientation(testCase)
            % Test that toSequenceFormat produces [channels x time] orientation
            N = 5; winLen = 128; numChan = 9;
            rawArray = rand(N, winLen, numChan);
            labels = randi(6, N, 1);
            [seqs, Y] = toSequenceFormat(rawArray, labels);

            testCase.verifyEqual(numel(seqs), N);
            testCase.verifyEqual(size(seqs{1}, 1), numChan, 'Channel dimension must be first (rows)');
            testCase.verifyEqual(size(seqs{1}, 2), winLen, 'Time dimension must be second (columns)');
            testCase.verifyTrue(iscategorical(Y));
        end

        function testNoDataLeakageInStats(testCase)
            testCase.assumeNotEmpty(testCase.Preprocessed, 'Dataset must be available');
            pp = testCase.Preprocessed;

            % Verify mu and sigma were calculated purely on training set indices
            trainFeatures = testCase.Dataset.X_train(pp.trainIdx, :);
            expectedMu = mean(trainFeatures, 1);
            expectedSigma = std(trainFeatures, 0, 1);
            expectedSigma(expectedSigma == 0) = 1;

            testCase.verifyEqual(pp.mu, expectedMu, 'AbsTol', 1e-10, 'mu must match train split exactly');
            testCase.verifyEqual(pp.sigma, expectedSigma, 'AbsTol', 1e-10, 'sigma must match train split exactly');
        end

        function testConsistentPreprocessing(testCase)
            testCase.assumeNotEmpty(testCase.Preprocessed, 'Dataset must be available');
            pp = testCase.Preprocessed;

            % Take a raw sample from test
            sampleRaw = testCase.Dataset.X_test(1, :);
            norm1 = (sampleRaw - pp.mu) ./ pp.sigma;
            norm2 = zscoreApplyFeatures(sampleRaw, pp.mu, pp.sigma);

            testCase.verifyEqual(norm1, norm2, 'AbsTol', 1e-10, 'Feature normalization must be mathematically consistent');
        end

        function testPreprocessAndPredictConsistency(testCase)
            % Test treebagger or dummy model dispatch
            numFeat = 561;
            X_fake = rand(50, numFeat);
            y_fake = randi(6, 50, 1);
            rf = TreeBagger(10, X_fake, y_fake);

            params = struct('mu', zeros(1, numFeat), 'sigma', ones(1, numFeat), ...
                'rawMu', zeros(1, 9), 'rawSigma', ones(1, 9), ...
                'activityLabels', {testCase.Config.ActivityLabels}, ...
                'minConfidence', 0.1);

            testSample = rand(1, numFeat);
            [act1, conf1] = preprocessAndPredict(rf, 'rf', testSample, params, 'MinConfidence', 0.1);
            [act2, conf2] = predictActivity(rf, (testSample - params.mu) ./ params.sigma, params.activityLabels, 'MinConfidence', 0.1);

            testCase.verifyEqual(act1, act2, 'Activity labels from preprocessAndPredict and predictActivity must agree');
            testCase.verifyEqual(conf1, conf2, 'AbsTol', 1e-6, 'Confidence values must agree');
        end

        function testConfidenceValidity(testCase)
            % Verify confidence is within [0, 1] for probabilistic models
            X_fake = rand(50, 20);
            y_fake = randi(6, 50, 1);
            rf = TreeBagger(10, X_fake, y_fake);

            labels = {'W1','W2','W3','W4','W5','W6'};
            [~, conf, probs] = predictActivity(rf, rand(1, 20), labels);

            testCase.verifyGreaterThanOrEqual(conf, 0.0);
            testCase.verifyLessThanOrEqual(conf, 1.0);
            testCase.verifyEqual(sum(probs), 1.0, 'AbsTol', 1e-5);
        end

        function testStratifiedSplit(testCase)
            testCase.assumeNotEmpty(testCase.Preprocessed, 'Dataset must be available');
            pp = testCase.Preprocessed;
            yAll = testCase.Dataset.y_train(:);

            % Disjoint and complete
            testCase.verifyEmpty(intersect(pp.trainIdx, pp.valIdx), 'Train/val indices must be disjoint');
            testCase.verifyEqual(numel(pp.trainIdx) + numel(pp.valIdx), numel(yAll));

            % Every class present in both splits, with class proportions within 1 pp
            classes = unique(yAll);
            for k = 1:numel(classes)
                pTr = mean(yAll(pp.trainIdx) == classes(k));
                pVa = mean(yAll(pp.valIdx) == classes(k));
                testCase.verifyGreaterThan(pVa, 0, sprintf('Class %d missing from validation split', classes(k)));
                testCase.verifyLessThan(abs(pTr - pVa), 0.01, ...
                    sprintf('Class %d proportion differs between train and val (not stratified)', classes(k)));
            end
        end

        function testRawNormalizationTrainOnly(testCase)
            testCase.assumeNotEmpty(testCase.Preprocessed, 'Dataset must be available');
            pp = testCase.Preprocessed;
            testCase.assumeTrue(pp.hasRawSignals, 'Raw Inertial Signals required');
            % Normalized TRAIN windows must have ~zero mean / unit std per channel
            X = cat(2, pp.X_train_raw{:});           % [C x (N*L)]
            testCase.verifyLessThan(max(abs(mean(X, 2))), 1e-6, 'Train raw windows must be zero-mean per channel');
            testCase.verifyLessThan(max(abs(std(X, 0, 2) - 1)), 1e-3, 'Train raw windows must be unit-std per channel');
            % Validation windows are normalized with TRAIN stats, so they are not exactly zero-mean
            Xv = cat(2, pp.X_val_raw{:});
            testCase.verifyGreaterThan(max(abs(mean(Xv, 2))), 1e-9, 'Val stats suggest normalization used val data');
        end

        function testBoostingConfidenceIsBounded(testCase)
            % AdaBoostM2 returns weighted-vote scores; predictActivity must map them into [0,1]
            rng(1);
            X_fake = rand(120, 10);
            y_fake = repmat((1:6)', 20, 1);
            mdl = fitcensemble(X_fake, y_fake, 'Method', 'AdaBoostM2', 'NumLearningCycles', 20, ...
                'Learners', templateTree('MaxNumSplits', 4));
            labels = {'W1','W2','W3','W4','W5','W6'};
            [~, conf, probs] = predictActivity(mdl, rand(1, 10), labels);
            testCase.verifyGreaterThanOrEqual(conf, 0.0);
            testCase.verifyLessThanOrEqual(conf, 1.0);
            testCase.verifyEqual(sum(probs), 1.0, 'AbsTol', 1e-6);
        end

        function testSavedModelsLoadAndPredict(testCase)
            modelsDir = fullfile(fileparts(mfilename('fullpath')), '..', 'models');
            testCase.assumeTrue(isfile(fullfile(modelsDir, 'preprocessing_params.mat')), ...
                'Saved models required - run main.m first');
            testCase.assumeNotEmpty(testCase.Dataset, 'Dataset must be available');
            [models, params] = loadModels(modelsDir);
            names = fieldnames(models);
            testCase.verifyNotEmpty(names, 'At least one saved model must load');

            ds = testCase.Dataset;
            idx = 1;
            rawWindow = zeros(params.windowSize, numel(params.signalChannels));
            for c = 1:numel(params.signalChannels)
                rawWindow(:, c) = ds.testSignals.(params.signalChannels{c})(idx, :)';
            end
            for i = 1:numel(names)
                nm = names{i};
                if ismember(nm, {'svm','rf','boosting'})
                    x = ds.X_test(idx, :);
                else
                    x = rawWindow;
                end
                [act, conf, probs] = preprocessAndPredict(models.(nm), nm, x, params);
                testCase.verifyTrue(ischar(act) || isstring(act), [nm ': activity must be text']);
                testCase.verifyGreaterThanOrEqual(conf, 0, [nm ': confidence < 0']);
                testCase.verifyLessThanOrEqual(conf, 1, [nm ': confidence > 1']);
                testCase.verifyEqual(double(sum(probs)), 1, 'AbsTol', 1e-4, [nm ': probabilities must sum to 1']);
                testCase.verifyEqual(numel(probs), numel(params.activityLabels), [nm ': wrong number of classes']);
            end
        end
    end
end
