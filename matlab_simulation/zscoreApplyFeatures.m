function Xn = zscoreApplyFeatures(X, mu, sigma)
%ZSCOREAPPLYFEATURES Apply saved training-set z-score normalization to a
%[N x D] engineered-feature matrix (the ML branch, D=561 for UCI HAR):
%   Xn = (X - mu) ./ sigma
%
%   mu, sigma : 1xD row vectors, fit on TRAINING data only by
%               preprocessData.m and persisted via saveModels.m so that
%               inference-time normalization is IDENTICAL to
%               training-time normalization (single source of truth -
%               used by both preprocessData.m and predictActivity.m /
%               prepareMATLABMobileData.m, so they cannot drift apart).
%
%   Author: Human Motion Recognition Using IMUs project
    Xn = (X - mu) ./ sigma;
end
