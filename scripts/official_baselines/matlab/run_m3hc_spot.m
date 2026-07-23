function run_m3hc_spot(inputPath, outputPath)
% Run the official M3HC implementation on one SPOT benchmark dataset.

payload = load(inputPath, 'X');
X = double(payload.X);

dataset = struct();
dataset.data = X;
dataset.isLatent = false(1, size(X, 2));

maxCondSet = 10;
threshold = 0.05;
nLatent = 0;
tol = 1e-2;
correlationMode = false;
useTabu = true;
tabuSize = 100;
skeletonMethod = 'MMPC';

[estimatedAG, ~, ~, ~, ~, timing] = MMMHC_sim( ...
    dataset, maxCondSet, threshold, nLatent, tol, correlationMode, ...
    useTabu, tabuSize, skeletonMethod);
estimatedMAG = ag2mag(estimatedAG);
P = mag2pag(estimatedMAG);

save(outputPath, 'P', 'timing', 'maxCondSet', 'threshold', 'tol', ...
    'tabuSize', '-v7');
end

