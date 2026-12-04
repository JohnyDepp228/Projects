#ifndef CLASSIFIER_H
#define CLASSIFIER_H

#pragma once
#include "classifierlayer.h"
#include <cmath>
#include <iostream>

class Classifier
{
public:
    Classifier();
    ~Classifier();

    std::vector<double> Forward(const std::vector<double> &input);

    bool HasNanOrInf(const std::vector<double> &vec);

    std::vector<double> Backpropagetion(const std::vector<double> &output);

private:
    const int numOfLayers = 4;
    std::vector<ClassifierLayer> layers;
    const int inputLayerSize = 20;
    const int firstLayerSize = 15;
    const int secondLayerSize = 10;
    const int thridLayerSize = 5;
    const int outputLayerSize = 3;
};

#endif