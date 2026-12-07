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

    std::vector<double> Backpropagetion(const std::vector<double> &output,int correctneuronIdx);

    //Setters

    void SetLayerSize(int numberOfLayers);


    //Getters 

    std::vector<double> GetOutputError() const;

private:
    int numOfLayers = 4;
    std::vector<int> layersSize;
    std::vector<ClassifierLayer> layers;
    std::vector<double> outputError;
    int inputLayerSize = 20;
    int firstLayerSize = 15;
    int secondLayerSize = 10;
    int thridLayerSize = 5;
    int outputLayerSize = 3;
};

#endif