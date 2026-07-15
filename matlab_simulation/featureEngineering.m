function features = featureEngineering(signalWindow)
%FEATUREENGINEERING Extract a 13-dimensional statistical/time-domain
%feature vector from one raw signal window:
%
%       1.  Mean
%       2.  Standard deviation
%       3.  Max
%       4.  Min
%       5.  Median
%       6.  Peak-to-peak (max - min)
%       7.  Energy (sum of squares)
%       8.  Jerk (std of first difference)
%       9.  Interquartile range (Q3 - Q1)
%       10. Zero-crossing rate
%       11. Skewness
%       12. Kurtosis
%       13. RMS
%
%   NOT MODIFIED from the original implementation. IMPORTANT SCOPE NOTE:
%   this simplified 13-feature set is NOT the official UCI HAR 561-feature
%   recipe (which additionally includes FFT/frequency-domain features,
%   autocorrelation, angle-between-vectors features, etc., computed
%   across many signal variants). It exists as a lightweight, documented
%   fallback for custom (e.g. MATLAB Mobile) data - see
%   prepareMATLABMobileData.m - and is NOT a drop-in feature source for
%   the SVM/Random Forest/Boosting models, which were trained on the
%   real 561-d UCI HAR features and expect that exact feature space.
%
%   features = FEATUREENGINEERING(signalWindow) where signalWindow is a
%   1-D numeric vector, returns a 1x13 row vector.
%
%   Author: Human Motion Recognition Using IMUs project

    signalWindow = signalWindow(:); % ensure column vector

    mu   = mean(signalWindow);
    sd   = std(signalWindow);
    mx   = max(signalWindow);
    mn   = min(signalWindow);
    med  = median(signalWindow);
    ptp  = mx - mn;
    energy = sum(signalWindow .^ 2);
    jerk = std(diff(signalWindow));

    q = quantile(signalWindow, [0.25 0.75]);
    iqr_ = q(2) - q(1);

    zeroCrossings = sum(abs(diff(sign(signalWindow)))) / 2;

    sk = skewness(signalWindow);
    ku = kurtosis(signalWindow);

    rmsVal = sqrt(mean(signalWindow .^ 2));

    features = [mu, sd, mx, mn, med, ptp, energy, jerk, iqr_, ...
                zeroCrossings, sk, ku, rmsVal];
end
