#ifndef IMAGE_H
#define IMAGE_H

#pragma once
#include "stb_image.h"
#include <vector>
#include <string>

class Image
{
public:
    Image();
    ~Image();

    std::vector<double> LoadImage(std::string imagePath, int color,int &imgHeightLoaded,int &imgWidthLoaded);

    void NormalizeImgColor(std::vector<double> &color);

    std::vector<double> GetRedMatrix() const;
    std::vector<double> GetGreenMatrix() const;
    std::vector<double> GetBlueMatrix() const;

    void ImgPadding(std::vector<double> & matrix);
    std::vector<double> SetImage(std::string imagePath);

    void BilinearInterpolation(std::vector<double> &matrix,int imgHeightLoaded,int imgWidthLoaded) ;

    void SetPath(std::string path);

private:

std::vector<double> R;
std::vector<double> G;
std::vector<double> B;
const int imgHeight = 16;
const int imgWidth = 16;
std::string path;


int imgHeightLoaded = 0;
int imgWidthLoaded = 0;
};

#endif