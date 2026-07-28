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
% trainLabels = allLabels(trainIndices);

testImages = allImages(testIndices);
testLabels = allLabels(testIndices);

testAccuracy = model_testing(trainedModel, testImages, testLabels);

totalNumberOfTestImages = length(testImages);
predictedLabels = zeros(totalNumberOfTestImages, 1);

wrongCount = 0;

for i = 1:totalNumberOfTestImages

    originalImage = testImages{i};

    preprocessedImage = image_preprocess(originalImage);
    imageFeatures = feature_extract(preprocessedImage);

    predictedLabels(i) = predict(trainedModel, imageFeatures);

    if predictedLabels(i) ~= testLabels(i)
        wrongCount = wrongCount + 1;
    end

end

correctCount = totalNumberOfTestImages - wrongCount;

fprintf('\nSAZETAK\n');
fprintf('Ukupan broj slika: %d\n', numTotalImages);
fprintf('Ukupan broj osoba: %d\n', numTotalPersons);
fprintf('Broj slika za trening: %d\n', length(trainImages));
fprintf('Broj slika za testiranje: %d\n', length(testImages));
fprintf('Tocno prepoznatih test slika: %d\n', correctCount);
fprintf('Pogresno prepoznatih test slika: %d\n', wrongCount);
fprintf('Tocnost modela: %.2f %%\n', testAccuracy);
fprintf('=============================\n\n');

end