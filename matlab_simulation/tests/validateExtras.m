% VALIDATEEXTRAS - demoInference for all models, synthetic IMU simulation, MATLAB Mobile adapter check
cd(fullfile(fileparts(mfilename('fullpath')), '..')); addpath(genpath(pwd));
names = {'svm','rf','boosting','cnn','lstm','cnn_lstm'};
for i = 1:numel(names), for k = [1 500 2000], demoInference(names{i}, k); end, end
sim = simulateAdvancedIMU();
% MATLAB Mobile adapter check on synthetic phone-like stream (m/s^2, 100 Hz)
cfg = getConfig(); fs = 100; t = (0:1/fs:10-1/fs)';
acc = 9.80665*[1 + 0.3*sin(2*pi*1.8*t), 0.15*sin(pi*1.8*t), 0.1*cos(2*pi*1.8*t)];
gyr = [0.5*sin(pi*1.8*t), 0.4*cos(2*pi*1.8*t), 0.3*sin(pi*1.8*t)];
[w, meta] = prepareMATLABMobileData([], cfg, 'Accel', acc, 'Gyro', gyr, 'Timestamps', seconds(t));
fprintf('Mobile adapter: %d windows of size [%d x %d], fs=%g, mean total_acc_x=%.3f g\n', size(w,1), size(w,2), size(w,3), meta.samplingFrequency, mean(w(:,:,1),'all'));
[models, params] = loadModels('models', {'cnn'});
[a, c] = preprocessAndPredict(models.cnn, 'cnn', squeeze(w(1,:,:)), params, 'ApplyFilter', false);
fprintf('Mobile adapter -> cnn prediction on synthetic walking stream: %s (%.2f)\n', a, c);
