#include "classifierlayer.h"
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
    weights.SetNeuronWeightsNumber(currentLayerSize * nextLayerSize);
    weights.InitWeights(currentLayerSize);
}

int ClassifierLayer::Idx(int currentLayerNeuronIndex,int nextLayerNeuronIndex) {
    return currentLayerNeuronIndex * nextLayerSize + nextLayerNeuronIndex;
}

std::vector<double> ClassifierLayer::Forward(const std::vector<double> inputs) {
    this->inputs = inputs;
    if(inputs.size() != this->currentLayerSize){
        throw std::string("Input size set incorrect.Current layer size set:\t" +std::to_string(this->currentLayerSize) + "\tand input layer sent size is:\t" + std::to_string(inputs.size()));
    }
    
    std::vector<double> output(nextLayerSize,0.0);
    
    for(int i = 0; i < this->currentLayerSize; i ++){
        for(int j = 0; j < this->nextLayerSize; j ++ ){
            output[j] += inputs[i] * weights.GetWeight(Idx(i,j)) + weights.GetBias(Idx(i,j));
        }
    }
    this->beforeReLu = output;
    return output;
}


double ClassifierLayer::ReLu(double data) {
    return (data > 0.0) ? data : 0.0;
}

double ClassifierLayer::DiractiveReLu(double data) {
    return (data > 0.0) ? 1 : 0.0;
}

void ClassifierLayer::ApplyReLu(std::vector<double> &output) {
    for(auto &n : output){
        n = ReLu(n);
    }
}

void ClassifierLayer::ApplySoftmax(std::vector<double> &output) {
    double sum = 0.0;
    for(const auto &n: output){
        sum += std::exp(n);
    }
    for(int i =0;i < output.size();i ++ ){
        output[i] = std::exp(output[i]) / sum;
    }
}

std::vector<double> ClassifierLayer::CalculateOutputLayerError(int correctneuronIdx,const std::vector<double> &output) {

    errors.resize(output.size());

    for(int i =0;i < errors.size();i ++ ){
        double target = (i == correctneuronIdx) ? 1.0 : 0.0;
    
        errors[i] = target - output[i]; 
    }

    return errors;
}

std::vector<double> ClassifierLayer::CalculateHiddenLayerError(const std::vector<double> &errors) {
    for(int i = 0; i < currentLayerSize;   i ++){
        double sum = 0.0;
        for(int j = 0; j < errors.size(); j++){
            sum += errors[j] * weights.GetWeight(Idx(i,j)); 
        }
        this->errors[i] = sum * DiractiveReLu(beforeReLu[i]);
    }

    return this->errors;
}

void ClassifierLayer::Backpropagetion(const std::vector<double> &outputErrors) {
    weights.UpdateWights(outputErrors, this->inputs);
}



