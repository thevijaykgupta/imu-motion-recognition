function y = butterLowpassFilter(data, cutoff, fs, order)
%BUTTERLOWPASSFILTER Zero-phase Butterworth low-pass filter applied
%row-wise (each row = one windowed signal sample) via filtfilt along the
%time dimension.
%
%   y = BUTTERLOWPASSFILTER(data, cutoff, fs, order)
%
%   data   : [N x L] matrix, one signal window per row, OR a single
%            [1 x L] / [L x 1] vector
%   cutoff : Hz, low-pass cutoff frequency (default 5)
%   fs     : Hz, sampling frequency (default 50)
%   order  : Butterworth filter order (default 4)
%
%   Single source of truth for both preprocessData.m (training) and
%   prepareMATLABMobileData.m (inference on new MATLAB Mobile data), so
%   the two can never apply different filtering.
%
%   Author: Human Motion Recognition Using IMUs project

    if nargin < 2 || isempty(cutoff), cutoff = 5;  end
    if nargin < 3 || isempty(fs),     fs = 50;     end
    if nargin < 4 || isempty(order),  order = 4;   end

    nyquist = fs / 2;
    Wn = min(cutoff / nyquist, 0.99);  % guard against cutoff >= Nyquist
    [b, a] = butter(order, Wn, 'low');

    isRowVec = isvector(data) && size(data,1) == 1;
    if isRowVec
        y = filtfilt(b, a, data(:))';
    else
        y = filtfilt(b, a, data')';  % filter along time (columns after transpose)
    end
end
