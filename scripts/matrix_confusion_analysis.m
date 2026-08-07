function matrix_confusion_analysis()

clc; close all;

S = load('trainedModel.mat', 'trainedModel');
trainedModel = S.trainedModel;

[allImages, allLabels] = load_dataset();

numTotalImages = length(allImages);
rng(1);
shuffledIndices = randperm(numTotalImages);

numTrain = round(0.7 * numTotalImages);
testIndices = shuffledIndices(numTrain+1:end);

testImages = allImages(testIndices);
testLabels = allLabels(testIndices);

totalNumberOfTestImages = length(testImages);
predictedLabels = zeros(totalNumberOfTestImages, 1);

fprintf('Izracun predikcija\n');

for i = 1:totalNumberOfTestImages

    originalImage = testImages{i};

    preprocessedImage = image_preprocess(originalImage);
    imageFeatures = feature_extract(preprocessedImage);

    predictedLabels(i) = predict(trainedModel, imageFeatures);

    if mod(i, 50) == 0 || i == totalNumberOfTestImages
        fprintf('Obradeno %d/%d test slika\n', i, totalNumberOfTestImages);
    end

end

figure('Position', [50 50 1600 1000]);

confusionChart = confusionchart(testLabels, predictedLabels);

confusionChart.Title = 'Matrica konfuzije';
confusionChart.XLabel = 'Predikcija';
confusionChart.YLabel = 'Stvarna klasa';
confusionChart.FontSize = 8;

resultsFolder = fullfile(pwd, 'results');

if ~isfolder(resultsFolder)
    mkdir(resultsFolder);
end

saveas(gcf, fullfile(resultsFolder, 'confusion_matrix.png'));

fprintf('Matrica konfuzije spremljena u results/confusion_matrix.png\n');

end