function wrong_prediction_analysis()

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

wrongImages = {};
actualLabels = [];
predictedLabels = [];

fprintf('Provjera pogresnih predikcija...\n');

for i = 1:totalNumberOfTestImages

    originalImage = testImages{i};

    preprocessedImage = image_preprocess(originalImage);
    imageFeatures = feature_extract(preprocessedImage);

    predictedLabel = predict(trainedModel, imageFeatures);
    actualLabel = testLabels(i);

    if predictedLabel ~= actualLabel
        wrongImages{end+1} = originalImage;
        actualLabels(end+1) = actualLabel;
        predictedLabels(end+1) = predictedLabel;

        fprintf('Pogreska %d: stvarno %03d, predikcija %03d\n', ...
            length(wrongImages), actualLabel, predictedLabel);
    end

end

wrongCount = length(wrongImages);

fprintf('\nUkupno pogresnih predikcija: %d od %d\n', wrongCount, totalNumberOfTestImages);

numberOfImagesToShow = min(25, wrongCount);

figure;
tiledlayout(5, 5);

for i = 1:numberOfImagesToShow
    nexttile;
    imshow(wrongImages{i});
    title(sprintf('S:%03d P:%03d', actualLabels(i), predictedLabels(i)));
end

sgtitle(sprintf('Prvih %d pogresnih predikcija od ukupno %d', numberOfImagesToShow, wrongCount));

wrongTable = table(actualLabels', predictedLabels', ...
    'VariableNames', {'ActualLabel', 'PredictedLabel'});

resultsFolder = fullfile(pwd, 'results');

if ~isfolder(resultsFolder)
    mkdir(resultsFolder);
end

writetable(wrongTable, fullfile(resultsFolder, 'wrong_predictions.csv'));

fprintf('Pogresne predikcije spremljene u results/wrong_predictions.csv\n');

end