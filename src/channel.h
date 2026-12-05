#ifndef CHANNEL_H
#define CHANNEL_H

#pragma once
#include "channelmap.h"

class Channel
{
public:
    Channel();
    ~Channel();

    void SetImageMatrix(const std::vector<double>&);

    std::vector<double> GetImageMatrix() const;

    std::vector<Maps> Forward(const std::vector<Maps> &);

    std::vector<Maps> Backpropagetion(const std::vector<Maps>&errorMaps);

    void SetSize(int size);

    std::vector<double> GMPClassifier();

private:
    std::vector<ChannelMap> channelMaps;
    std::vector<double> imgMatrix; 
    int size = 1;
    bool init = false;
};

std::vector<double> operator+ (const std::vector<double> &vec1,const std::vector<double> &vec2);
#endif