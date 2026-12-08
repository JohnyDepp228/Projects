#ifndef CLASSIFIERWEIGHT_H
#define CLASSIFIERWEIGHT_H

#pragma once
#include <vector> 
#include <cmath>
#include <string>
#include <random>

class ClassifierWeight
{
public:
    ClassifierWeight();
    ~ClassifierWeight();

    double Rand(double leftBorder,double rightBorder);

    void InitWeights(int currentLayerSize);

    void UpdateWights(const std::vector<double> &errors,const std::vector<double> &input);

    void UpdateBias(const std::vector<double> &errors);

    //Setters 

    void SetNeuronWeightsNumber(int number,int nextLayersize);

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