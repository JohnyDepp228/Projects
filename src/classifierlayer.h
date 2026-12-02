#ifndef CLASSIFIERLAYER_H
#define CLASSIFIERLAYER_H

#pragma once
#include "classifierweight.h"

class ClassifierLayer
{
public:
    ClassifierLayer();
    ~ClassifierLayer();

    void SetWeightsSize( int currentLayerSize,int nextLayerSize);

    int Idx(int currentLayerNeuronIndex,int nextLayerNeuronIndex);

    std::vector<double> Forward(const std::vector<double> inputs);

    double ReLu(double data);

    double DiractiveReLu(double data);

    void ApplyReLu(std::vector<double> &output);

    void ApplySoftmax(std::vector<double> &output);

    std::vector<double> CalculateOutputLayerError(int correctneuronIdx,const std::vector<double> &output);

    std::vector<double> CalculateHiddenLayerError(const std::vector<double> &errors);

    void Backpropagetion(const std::vector<double> &outputErrors);

private:
    std::vector<double> inputs;
    std::vector<double> errors;
    std::vector<double> beforeReLu;
    ClassifierWeight weights;
    int currentLayerSize = 1;
    int nextLayerSize = 1;


};

#endif