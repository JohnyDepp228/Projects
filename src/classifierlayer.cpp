#include "classifierlayer.h"
#include <algorithm>
#include <string>

ClassifierLayer::ClassifierLayer()
{

}

ClassifierLayer::~ClassifierLayer()
{

}

void ClassifierLayer::SetWeightsSize( int currentLayerSize,int nextLayerSize) {
    this->inputs.resize(currentLayerSize);
    this->errors.resize(currentLayerSize);
    this->currentLayerSize = currentLayerSize;
    this->nextLayerSize = nextLayerSize;
    weights.SetNeuronWeightsNumber(currentLayerSize * nextLayerSize,nextLayerSize);
    weights.InitWeights(currentLayerSize);
}

std::vector<double> ClassifierLayer::GetBeforeReLu() const {
    return this->beforeReLu;
}

int ClassifierLayer::Idx(int currentLayerNeuronIndex,int nextLayerNeuronIndex) {
    return currentLayerNeuronIndex * nextLayerSize + nextLayerNeuronIndex;
}

std::vector<double> ClassifierLayer::Forward(const std::vector<double> &inputs) {
    this->inputs = inputs;
    if(inputs.size() != this->currentLayerSize){
        throw std::string("Input size set incorrect.Current layer size set:\t" +std::to_string(this->currentLayerSize) + "\tand input layer sent size is:\t" + std::to_string(inputs.size()));
    }
    
    std::vector<double> output(nextLayerSize,0.0);
    
    for(int i = 0; i < this->currentLayerSize; i ++){
        for(int j = 0; j < this->nextLayerSize; j ++ ){
            output[j] += inputs[i] * weights.GetWeight(Idx(i,j));
        }
    }
   
        for(int j = 0; j < this->nextLayerSize; j ++ ){
            output[j] +=  weights.GetBias(j);
        }
    this->beforeReLu = output;
    return output;
}


double ClassifierLayer::ReLu(double data) {
    return (data > 0.0) ? data : 0.0;
}

double ClassifierLayer::DiractiveReLu(double data) {
    return (data > 0.0) ? 1.0 : 0.0;
}

void ClassifierLayer::ApplyReLu(std::vector<double> &output) {
    for(auto &n : output){
        n = ReLu(n);
    }
}

void ClassifierLayer::ApplySoftmax(std::vector<double> &output) {
    double sum = 0.0;
    double maxVal = *std::max_element(output.begin(), output.end());

    for( auto &n: output){
        n = std::exp(n - maxVal);
        sum += n;
    }
    for( auto &n: output){
        n /= sum;
    }
}

std::vector<double> ClassifierLayer::CalculateOutputLayerError(int correctneuronIdx,const std::vector<double> &output) {

    outputErrors.resize(output.size());

    for(int i =0;i < outputErrors.size();i ++ ){
        double target = (i == correctneuronIdx) ? 1.0 : 0.0;
    
        outputErrors[i] = target - output[i]; 
    }

    return outputErrors;
}

std::vector<double> ClassifierLayer::CalculateHiddenLayerError(const std::vector<double> &errors,const std::vector<double> &beforeReLu) {
    if(beforeReLu.size() != currentLayerSize){
        throw std::string("BeforeReLu size incorrect. BeforeReLu size:\t" + std::to_string(beforeReLu.size()) + "\tCurrentLayer size is: " + std::to_string(currentLayerSize));
    }
     if(errors.size() != nextLayerSize){
        throw std::string("errors size incorrect. errors size:\t" + std::to_string(beforeReLu.size()) + "\n nextLayerSize size is: " + std::to_string(currentLayerSize));
    }
    for(int i = 0; i < currentLayerSize;   i ++){
        double sum = 0.0;
        for(int j = 0; j < nextLayerSize; j++){
            sum += errors[j] * weights.GetWeight(Idx(i,j)); 
        }
        this->errors[i] = sum * DiractiveReLu(beforeReLu[i]);
    }

    return this->errors;
}

std::vector<double> ClassifierLayer::CalculateInputLayerError(const std::vector<double> &errors) {
    std::vector<double> inputErrors(currentLayerSize,0.0);
    for(int i = 0; i < currentLayerSize;   i ++){
        double sum = 0.0;
        for(int j = 0; j < errors.size(); j++){
            inputErrors[i] += errors[j] * weights.GetWeight(Idx(i,j)); 
        }
    }

    return inputErrors;
}

void ClassifierLayer::Backpropagetion(const std::vector<double> &outputErrors) {
    weights.UpdateWights(outputErrors, this->inputs);
}



