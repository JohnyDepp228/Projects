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
    double std = std::sqrt(2.0/(double)currentLayerSize);
    std::mt19937 gen(42);
    std::normal_distribution<double> distribution(0.0,std);
    for(auto &n: weights){
        n = distribution(gen);
    }
}
void ClassifierWeight::UpdateWights(const std::vector<double> &errors,const std::vector<double> &input) {
    if(weights.size() != (input.size() * errors.size())){
        throw std::string("Invalid errors size. Weights size:\t" + std::to_string(weights.size()) + "\t and Errors size is:\t" + std::to_string(input.size() * errors.size()));
    }
    for(int j =0;j < input.size();j++){
        for(int i =0;i < errors.size();i++){
            int idx = j * errors.size() + i;
            weights[idx] += ((LR * errors[i]) * input[j]); 
        }
    }
    if(errors.size() != bias.size()){
        throw std::string("bias and errors size invalid");
    }
    for(int i =0;i < errors.size();i++){
            bias[i] += LR * errors[i];
        }
    
}
void ClassifierWeight::UpdateBias(const std::vector<double> &errors) {
    
}
void ClassifierWeight::SetNeuronWeightsNumber(int number,int nextLayersize) {
    this->weights.resize(number,0.1);
    this->bias.resize(nextLayersize,1.0);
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


