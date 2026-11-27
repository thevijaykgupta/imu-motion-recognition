%% RUNTESTS - Run MATLAB Unit Test Suite for Human Motion Recognition
%
% Executes PipelineUnitTest and reports PASS/FAIL status.

function results = runPipelineTests()
    import matlab.unittest.TestSuite;
    import matlab.unittest.TestRunner;
    import matlab.unittest.plugins.DiagnosticsValidationPlugin;

    fprintf('=================================================================\n');
    fprintf('  RUNNING HUMAN MOTION RECOGNITION MATLAB UNIT TESTS\n');
    fprintf('=================================================================\n');

    baseDir = fileparts(mfilename('fullpath'));
    addpath(baseDir);
    addpath(fullfile(baseDir, '..'));

    suite = TestSuite.fromFile(fullfile(baseDir, 'PipelineUnitTest.m'));
    runner = TestRunner.withTextOutput();
    results = runner.run(suite);

    fprintf('\n=================================================================\n');
    fprintf('  TEST SUMMARY: %d Passed, %d Failed, %d Incomplete\n', ...
        sum([results.Passed]), sum([results.Failed]), sum([results.Incomplete]));
    fprintf('=================================================================\n');
end
