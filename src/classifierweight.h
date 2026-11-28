#ifndef CLASSIFIERWEIGHT_H
#define CLASSIFIERWEIGHT_H

#pragma once
#include <vector> 
#include <cmath>
#include <string>

class ClassifierWeight
{
public:
    ClassifierWeight();
    ~ClassifierWeight();

    void UpdateWights(const std::vector<double> &errors,double neuronInput);

    //Setters 

    void SetNeuronWeightsNumber(int number);

    void SetLR(double LR);

    //Getters

    std::vector<double> GetNeuronWeights() const;

    std::vector<double> GetNeuronBiases() const;

    double GetWeight(int idx) const;

    double GetBias(int idx) const;

private:
    std::vector<double> weights;
    std::vector<double> bias;
    double LR = 0.01;
};

#endif