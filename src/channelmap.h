#ifndef CHANNELMAP_H
#define CHANNELMAP_H

#pragma once
#include "filters.h"
#include "maps.h"
#include "config.h"
#include <cmath>



class ChannelMap
{
public:
    ChannelMap();
    ~ChannelMap();
    void InitializeChannelParametrs(unsigned int);
    std::vector<double> Forward(const std::vector<Maps>&);
    std::vector<Maps> Baсkpropagetion(const std::vector<double>&);
    double GetGMP();

    void SaveChannelSettings(std::string path,int mapIdx);

    void ReadChannelSettings(std::string path);
    //Getters

    int GetFiltersNum() const ;

private:
    std::vector<Filters> filters;
    Maps map;
    std::vector<Maps> imagesInputBeforeActivateFunction;
    std::string type;
};

#endif