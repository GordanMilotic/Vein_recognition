clc; clear; close all;

[file, path] = uigetfile('*.bmp', 'Odaberi sliku za prikaz predobrade');

if isequal(file, 0)
    disp('Nije odabrana slika');
    return;
end

imagePath = fullfile(path, file);

originalImage = imread(imagePath);
preprocessedImage = image_preprocess(originalImage);

figure;

subplot(1,2,1);
imshow(originalImage);
title('Originalna slika');

subplot(1,2,2);
imshow(preprocessedImage);
title('Predobradena slika');

resultsFolder = fullfile(pwd, 'results');

if ~isfolder(resultsFolder)
    mkdir(resultsFolder);
end

saveas(gcf, fullfile(resultsFolder, 'preprocessing_example.png'));

fprintf('Primjer predobrade spremljen u results/preprocessing_example.png\n');