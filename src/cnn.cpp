#include "cnn.h"

CNN::CNN()
{
    this->channels.resize(this->channelsNum);
    int size = 10;
    for(int i = 0;  i < this->channelsNum; i ++){
        channels[i].SetSize(size);
        size*= 2;
    }
}

CNN::~CNN()
{

}
std::vector<double> CNN::Forward(const std::vector<double> &image) {
    std::vector<Maps> map(1);
    map[0].SetMap(image);
    for(int i = 0;i < this->channelsNum - 1;i++){
        map = channels[i].Forward(map);
      
    }
    map = channels[this->channelsNum - 1].Forward(map);
   
    std::vector<double> input =  channels[this->channelsNum - 1].GMPClassifier();
    return  cl.Forward(input);
}

void CNN::Backpropagetion(const std::vector<double> &output,int correctneuronIdx) {
    std::vector<double> flatError = cl.Backpropagetion(output,correctneuronIdx); 

    size_t numMaps = flatError.size(); 
    
    std::vector<Maps> errorMaps(numMaps);
    
    for(size_t m = 0; m < numMaps; m++) {
        std::vector<double> singleError = { flatError[m]};
        errorMaps[m].SetErrorMap(singleError); 
    }
    
   
    std::vector<Maps> map = errorMaps;
    for(int i = this->channelsNum - 1; i >= 0; i--) {
        
        map = channels[i].Backpropagetion(map);
       
    }
}

double CNN::GetOutputError(const std::vector<double> &output,int correctneuronIdx) const {
    double loss = 0.0;
    
    for(size_t i = 0; i < output.size(); ++i) {
        double target = (i == correctneuronIdx) ? 1.0 : 0.0;
        loss -= target * std::log(output[i] + 1e-15); 
    }
    return loss;
}
