#include "channel.h"
#include <string>


Channel::Channel()
{

}

Channel::~Channel()
{

}
void Channel::SetImageMatrix(const std::vector<double> &imgMatrix) {
    this->imgMatrix = imgMatrix;
}
std::vector<double> Channel::GetImageMatrix() const {
    return this->imgMatrix;
}

std::vector<Maps> Channel::Forward(const std::vector<Maps> &images) {
    if(size <= 0){
        throw std::string("Invalid channel size");
    }
    if(!init){
        for(int i =0;i < size;i++){
            channelMaps[i].InitializeChannelParametrs(images.size());
            
        }
        init = true;
    }
    std::vector<Maps> res(size);
    std::vector<double> temp;
    for(int i =0;i < size;i++){
        temp = channelMaps[i].Forward(images);
        res[i].SetMap(temp);
    }

    return res;
}

std::vector<Maps> Channel::Backpropagetion(const std::vector<Maps>&errorMaps) {
    std::vector<std::vector<Maps>> temp(size);
    Maps resMap;
    if(size != errorMaps.size()){
        throw std::string("Size of error maps doesn't equel to channel size. Error size: " + std::to_string(errorMaps.size())
        + " Channel size: " + std::to_string(size));
    }
    for(int i = 0; i < size;i ++){
        temp[i] = channelMaps[i].Baсkpropagetion(errorMaps[i].GetMapOfErrors());
    }
    std::vector<double> res;
    std::vector<Maps> errorsForPrevLayer = temp[0];
    for(int j = 0; j < errorsForPrevLayer.size();j ++ ){
        for(int i = 1;i < size;i ++){
            errorsForPrevLayer[j].SetErrorMap(errorsForPrevLayer[j].GetMapOfErrors() + temp[i][j].GetMapOfErrors());
        }
    }
    
    return errorsForPrevLayer;
}

std::vector<double> operator+ (const std::vector<double> &vec1,const std::vector<double> &vec2) {
    if(vec1.size() != vec2.size()){
        throw std::string("Can't multi vectors with different size");
    }
    else{
        std::vector<double> res(vec1.size());
        for(int i = 0;i < vec1.size();i++){
            res[i] = vec1[i] + vec2[i];
        }
        return res;
    }
}

void Channel::SetSize(int size) {
    this->size = size;
    channelMaps.resize(size);
}

std::vector<double> Channel::GMPClassifier(){
    std::vector<double> res(size);
    for(int i =0;i < size;i++){
        res[i] = channelMaps[i].GetGMP();
    }

    return res;
}
