#include "classifier.h"
#include "classifierlayer.h"
#include <string>

Classifier::Classifier()
{
    layers.resize(numOfLayers);
    layers[0].SetWeightsSize(inputLayerSize, firstLayerSize);
    layers[1].SetWeightsSize(firstLayerSize,secondLayerSize);
    layers[2].SetWeightsSize(secondLayerSize, thridLayerSize);
    layers[3].SetWeightsSize(thridLayerSize, outputLayerSize);
   
}

Classifier::~Classifier()
{

}
std::vector<double> Classifier::Forward(const std::vector<double> &input) {
    if(input.size() != inputLayerSize){
        throw std::string("Invlaid size of input");
    }

    // Input layer
    std::vector<double> tempRes = layers[0].Forward(input);
    if(HasNanOrInf(tempRes)){
        throw std::string("(Forward)NaN/Inf in layer 0 before ReLU(Classifier)");
    }
    layers[0].ApplyReLu(tempRes);
    for(int i = 1; i < layers.size() - 1; i++){
            tempRes = layers[i].Forward(tempRes);
        if(HasNanOrInf(tempRes)){
            throw std::string("(Forward)NaN/Inf in layer\t" + std::to_string(i) +"\tbefore ReLU(Classifier)");
        }
            layers[i].ApplyReLu(tempRes);
    }
    tempRes = layers[layers.size() - 1].Forward(tempRes);
    layers[layers.size() - 1].ApplySoftmax(tempRes);
   
    return tempRes;
}

bool Classifier::HasNanOrInf(const std::vector<double> &vec) {
    for (double n : vec) if (std::isnan(n) || std::isinf(n)) return true;
    	return false;
}

std::vector<double> Classifier::Backpropagetion(const std::vector<double> &output,int correctneuronIdx) {
    if(correctneuronIdx > outputLayerSize){
        throw std::string("Set invalid correst neuron");
    }
    std::vector<std::vector<double>> layersErrors(layers.size());
    std::vector<double> error = layers[layers.size() - 1].CalculateOutputLayerError(correctneuronIdx,output);
    this->outputError = error;
    layersErrors[layers.size() - 1] = error;
    for(int i = layers.size() - 1; i >= 1;i --){
        error = layers[i].CalculateHiddenLayerError(error, layers[i - 1].GetBeforeReLu());
        if(HasNanOrInf(error)){
            throw std::string("(Backprop)Errors has inf/Nan on layer(Classifier)" + std::to_string(i));
        }
        layersErrors[i - 1] = error;
    }
    error =  layers[0].CalculateInputLayerError(error);
    if(HasNanOrInf(error)){
        throw std::string("(Backprop)Errors has inf/Nan on layer 0(Classifier)");
    }


     for(int i = layers.size() - 1; i >= 0;i --){
        layers[i].Backpropagetion(layersErrors[i]);
    }
    return error;
}

void Classifier::SetLayerSize(int numberOfLayers) {
    this->numOfLayers = numberOfLayers;
    this->layersSize.resize(numberOfLayers);
    for(int i = 0; i < layersSize.size(); i++ ){
        std::cout << "Enter layer\t" << i << "\tsize:\t";
        std::cin >> layersSize[i];
        std::cout << std::endl;
    }
    layers.resize(numberOfLayers);
    for(int i = 0; i < layers.size() - 1;i++){
        layers[i].SetWeightsSize(layersSize[i], layersSize[i+1]);
    }
}

std::vector<double> Classifier::GetOutputError() const {
    return this->outputError;
}
