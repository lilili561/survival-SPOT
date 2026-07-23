function run_gps_spot(inputPath, outputPath)
% Run the official baseline GPS implementation on one SPOT benchmark dataset.

payload = load(inputPath, 'X');
X = double(payload.X);
Sigma = cov(X);
nSamples = size(X, 1);
nVariables = size(X, 2);

global DEBUG
DEBUG = 0;

Mode = struct();
Mode.ScoreType = 'MML';
Mode.RICF_tol = 1e-6;
Mode.MAGFlags = [1, 0];
Mode.Stages = [1, 1, 1, 1, 1];
P0 = zeros(nVariables, nVariables);

[P, Info] = Run_GPS(Sigma, nSamples, Mode, P0, []);
save(outputPath, 'P', 'Info', 'nSamples', '-v7');
end

