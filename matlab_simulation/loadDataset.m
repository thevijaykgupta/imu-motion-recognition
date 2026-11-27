function dataset = loadDataset(datasetPath)
%LOADDATASET Load the UCI HAR dataset (precomputed 561-feature vectors and
%raw Inertial Signals) from disk into a MATLAB struct.
%
%   dataset = LOADDATASET(datasetPath) reads the standard UCI HAR Dataset
%   folder structure:
%
%       datasetPath/train/X_train.txt
%       datasetPath/train/y_train.txt
%       datasetPath/train/Inertial Signals/*_train.txt
%       datasetPath/test/X_test.txt
%       datasetPath/test/y_test.txt
%       datasetPath/test/Inertial Signals/*_test.txt
%
%   If datasetPath does not exist, the function attempts to download and
%   unzip the dataset automatically. If automatic download fails (e.g. no
%   internet access on the machine running MATLAB), an error is thrown
%   with instructions for manual download.
%
%   NOT MODIFIED from the original implementation - this stage already
%   worked correctly (it already loads BOTH the 561-feature matrices AND
%   the raw 9-channel/128-sample Inertial Signals; the bug fixed elsewhere
%   in this project was that main.m/trainCNN/trainLSTM/trainCNNLSTM were
%   not USING the raw signals it already provides here).
%
%   OUTPUT dataset (struct) fields:
%       X_train, X_test        - [N x 561] precomputed feature matrices
%       y_train, y_test        - [N x 1]   integer activity labels (1-6)
%       activityLabels         - cellstr of the 6 activity names
%       trainSignals, testSignals - struct of raw 128-sample-window
%                                   Inertial Signals (9 channels each)
%
%   Author: Human Motion Recognition Using IMUs project

    if nargin < 1 || isempty(datasetPath)
        candidate1 = fullfile(pwd, 'data', 'UCI_HAR_Dataset');
        candidate2 = fullfile(pwd, 'data', 'UCI HAR Dataset');
        candidate3 = fullfile(pwd, '..', 'data', 'UCI HAR Dataset');
        candidate4 = fullfile(pwd, '..', 'data', 'UCI_HAR_Dataset');
        if isfolder(candidate1)
            datasetPath = candidate1;
        elseif isfolder(candidate2)
            datasetPath = candidate2;
        elseif isfolder(candidate3)
            datasetPath = candidate3;
        elseif isfolder(candidate4)
            datasetPath = candidate4;
        else
            datasetPath = candidate1;
        end
    end

    dataset = struct();
    dataset.activityLabels = { ...
        'WALKING', 'WALKING_UPSTAIRS', 'WALKING_DOWNSTAIRS', ...
        'SITTING', 'STANDING', 'LAYING'};

    if ~isfolder(datasetPath)
        fprintf('Dataset not found at %s\n', datasetPath);
        downloadDataset(datasetPath);
    else
        fprintf('Dataset found at %s\n', datasetPath);
    end

    %% --- Load precomputed feature vectors + labels -----------------
    trainXFile = fullfile(datasetPath, 'train', 'X_train.txt');
    trainYFile = fullfile(datasetPath, 'train', 'y_train.txt');
    testXFile  = fullfile(datasetPath, 'test',  'X_test.txt');
    testYFile  = fullfile(datasetPath, 'test',  'y_test.txt');

    assert(isfile(trainXFile), 'Missing file: %s', trainXFile);
    assert(isfile(testXFile),  'Missing file: %s', testXFile);

    fprintf('Loading feature matrices...\n');
    dataset.X_train = readmatrix(trainXFile, 'FileType', 'text');
    dataset.X_test  = readmatrix(testXFile,  'FileType', 'text');
    dataset.y_train = readmatrix(trainYFile, 'FileType', 'text');
    dataset.y_test  = readmatrix(testYFile,  'FileType', 'text');

    fprintf('  Training set: (%d, %d)\n', size(dataset.X_train,1), size(dataset.X_train,2));
    fprintf('  Test set:     (%d, %d)\n', size(dataset.X_test,1),  size(dataset.X_test,2));

    %% --- Load raw Inertial Signals (9 channels x 128 timesteps) ----
    signalTypes = { ...
        'total_acc_x', 'total_acc_y', 'total_acc_z', ...
        'body_acc_x',  'body_acc_y',  'body_acc_z', ...
        'body_gyro_x', 'body_gyro_y', 'body_gyro_z'};

    trainSignals = struct();
    testSignals  = struct();

    trainSigDir = fullfile(datasetPath, 'train', 'Inertial Signals');
    testSigDir  = fullfile(datasetPath, 'test',  'Inertial Signals');

    if isfolder(trainSigDir) && isfolder(testSigDir)
        fprintf('Loading raw inertial signal windows...\n');
        for i = 1:numel(signalTypes)
            sig = signalTypes{i};
            trainFile = fullfile(trainSigDir, [sig '_train.txt']);
            testFile  = fullfile(testSigDir,  [sig '_test.txt']);
            if isfile(trainFile) && isfile(testFile)
                trainSignals.(sig) = readmatrix(trainFile, 'FileType', 'text');
                testSignals.(sig)  = readmatrix(testFile,  'FileType', 'text');
            else
                warning('Inertial signal file missing for %s, skipping.', sig);
            end
        end
    else
        warning('Inertial Signals folders not found - raw signal workflows will be unavailable.');
    end

    dataset.trainSignals = trainSignals;
    dataset.testSignals  = testSignals;

    fprintf('Dataset loaded successfully.\n');
end

% =====================================================================
function downloadDataset(datasetPath)
%DOWNLOADDATASET Attempt to download & extract the UCI HAR dataset.
    url = ['https://archive.ics.uci.edu/ml/machine-learning-databases/' ...
           '00240/UCI%20HAR%20Dataset.zip'];
    parentDir = fileparts(datasetPath);
    if ~isfolder(parentDir)
        mkdir(parentDir);
    end
    zipPath = fullfile(parentDir, 'UCI_HAR_Dataset.zip');

    fprintf('Attempting to download UCI HAR Dataset...\n');
    try
        websave(zipPath, url);
        unzip(zipPath, parentDir);
        delete(zipPath);

        % The archive extracts to "UCI HAR Dataset" (with a space) -
        % normalize to the expected folder name.
        extracted = fullfile(parentDir, 'UCI HAR Dataset');
        if isfolder(extracted) && ~isfolder(datasetPath)
            movefile(extracted, datasetPath);
        end
        fprintf('Dataset downloaded and extracted successfully!\n');
    catch ME
        error(['Automatic dataset download failed (%s).\n' ...
               'Please download manually from:\n' ...
               '  https://archive.ics.uci.edu/ml/datasets/human+activity+recognition+using+smartphones\n' ...
               'and extract it to:\n  %s'], ME.message, datasetPath);
    end
end
