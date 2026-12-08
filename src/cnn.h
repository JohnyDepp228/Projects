#ifndef CNN_H
#define CNN_H

#pragma once
#include "channel.h"
#include "classifier.h"
class CNN
{
public:
    CNN();
    ~CNN();

    std::vector<double> Forward(const std::vector<double> &image);

    void Backpropagetion(const std::vector<double> &output,int correctneuronIdx);

   double GetOutputError(const std::vector<double> &output,int correctneuronIdx) const;
private:
    Classifier cl;
    std::vector<Channel> channels; 
    int channelsNum = 2;
    int classifierLayersNum = 4;
};

#endif