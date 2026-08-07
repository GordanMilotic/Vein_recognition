function results_summary()

clc; close all;

S = load('trainedModel.mat', 'trainedModel');
trainedModel = S.trainedModel;

[allImages, allLabels] = load_dataset();

numTotalImages = length(allImages);
numTotalPersons = length(unique(allLabels));

rng(1);
shuffledIndices = randperm(numTotalImages);

numTrain = round(0.7 * numTotalImages);
trainIndices = shuffledIndices(1:numTrain);
testIndices = shuffledIndices(numTrain+1:end);

trainImages = allImages(trainIndices);

testImages = allImages(testIndices);
testLabels = allLabels(testIndices);

totalNumberOfTestImages = length(testImages);

firstImage = testImages{1};
firstPreprocessedImage = image_preprocess(firstImage);
firstImageFeatures = feature_extract(firstPreprocessedImage);
featureLength = length(firstImageFeatures);

testFeatureMatrix = zeros(totalNumberOfTestImages, featureLength);

fprintf('Priprema feature matrice za sazetak rezultata...\n');

for i = 1:totalNumberOfTestImages

    originalImage = testImages{i};

    preprocessedImage = image_preprocess(originalImage);
    imageFeatures = feature_extract(preprocessedImage);

    testFeatureMatrix(i, :) = imageFeatures;

    if mod(i, 50) == 0 || i == totalNumberOfTestImages
        fprintf('Obradeno %d/%d test slika\n', i, totalNumberOfTestImages);
    end

end

fprintf('Predikcija test skupa...\n');

predictedLabels = predict(trainedModel, testFeatureMatrix);

wrongCount = sum(predictedLabels ~= testLabels);
correctCount = totalNumberOfTestImages - wrongCount;
testAccuracy = (correctCount / totalNumberOfTestImages) * 100;

fprintf('\nSAZETAK\n');
fprintf('Ukupan broj slika: %d\n', numTotalImages);
fprintf('Ukupan broj osoba: %d\n', numTotalPersons);
fprintf('Broj slika za trening: %d\n', length(trainImages));
fprintf('Broj slika za testiranje: %d\n', length(testImages));
fprintf('Tocno prepoznatih test slika: %d\n', correctCount);
fprintf('Pogresno prepoznatih test slika: %d\n', wrongCount);
fprintf('Tocnost modela: %.2f %%\n', testAccuracy);
fprintf('=============================\n\n');

resultsFolder = fullfile(pwd, 'results');

if ~isfolder(resultsFolder)
    mkdir(resultsFolder);
end

summaryFile = fullfile(resultsFolder, 'results_summary.txt');

fileID = fopen(summaryFile, 'w');

fprintf(fileID, 'SAZETAK\n');
fprintf(fileID, 'Ukupan broj slika: %d\n', numTotalImages);
fprintf(fileID, 'Ukupan broj osoba: %d\n', numTotalPersons);
fprintf(fileID, 'Broj slika za trening: %d\n', length(trainImages));
fprintf(fileID, 'Broj slika za testiranje: %d\n', length(testImages));
fprintf(fileID, 'Tocno prepoznatih test slika: %d\n', correctCount);
fprintf(fileID, 'Pogresno prepoznatih test slika: %d\n', wrongCount);
fprintf(fileID, 'Tocnost modela: %.2f %%\n', testAccuracy);
fprintf(fileID, '=============================\n');

fclose(fileID);

fprintf('Sazetak rezultata spremljen u results/results_summary.txt\n');

matrix_confusion_analysis();
wrong_prediction_analysis();

end