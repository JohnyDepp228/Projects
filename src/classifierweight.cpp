#include "classifierweight.h"
#include <random>

ClassifierWeight::ClassifierWeight()
{

}

ClassifierWeight::~ClassifierWeight()
{

}
double ClassifierWeight::Rand(double leftBorder,double rightBorder) {
    static std::random_device rd;
    static std::mt19937 gen(rd());
    std::uniform_real_distribution<double> dis(leftBorder,rightBorder);
    return dis(gen);
}
void ClassifierWeight::InitWeights(int currentLayerSize) {
    double bound = 4.0 / (double)currentLayerSize;

    for(auto &n: weights){
        n = Rand(-bound,bound);
    }
}
void ClassifierWeight::UpdateWights(const std::vector<double> &errors,double neuronInput) {
    if(weights.size() != errors.size()){
        throw std::string("Invalid errors size. Weights size:\t" + std::to_string(weights.size()) + "\t and Errors size is:\t" + std::to_string(errors.size()));
    }
    for(int i =0;i < weights.size();i++){
        weights[i] += ((LR * errors[i]) * neuronInput);  
    }
}
void ClassifierWeight::SetNeuronWeightsNumber(int number) {
    this->weights.resize(number,0.1);
    this->bias.resize(number,0.2);
}

void ClassifierWeight::SetLR(double LR) {
    this->LR = LR;
}

std::vector<double> ClassifierWeight::GetNeuronWeights() const {
    return this->weights;
}

std::vector<double> ClassifierWeight::GetNeuronBiases() const {
    return this->bias;
}

double ClassifierWeight::GetWeight(int idx) const {
    return this->weights[idx];
}

double ClassifierWeight::GetBias(int idx) const {
    return this->bias[idx];
}


