#include "classifier.h"

Classifier::Classifier()
{
    layers.resize(numOfLayers);
    layers[0].SetWeightsSize(inputLayerSize, secondLayerSize);
    layers[1].SetWeightsSize(secondLayerSize,thridLayerSize);
    layers[2].SetWeightsSize(thridLayerSize, outputLayerSize);
   // layers[3].SetWeightsSize(outputLayerSize,1);
}

Classifier::~Classifier()
{

}
std::vector<double> Classifier::Forward(const std::vector<double> &input) {
    if(input.size() != inputLayerSize){
        throw std::string("Invlaid size of input");
    }

    auto ShowVec = [](const std::vector<double> &vec){
        for(const auto &n :vec){
            std::cout << n << " ";
        }
        std::cout << std::endl;
    };

    // Input layer
    std::vector<double> tempRes = layers[0].Forward(input);
    if(HasNanOrInf(tempRes)){
        throw std::string("NaN/Inf in layer 0 before ReLU");
    }
    layers[0].ApplyReLu(tempRes);
    if(HasNanOrInf(tempRes)){
        throw std::string("NaN/Inf in layer 0 after ReLU");
    }
    std::cout << "Layer size after 0:\t" << tempRes.size() << std::endl;
    ShowVec(tempRes);
    // Hidden layer 1
    std::vector<double> tempRes2 = layers[1].Forward(tempRes);
    if(HasNanOrInf(tempRes2)){
        throw std::string("NaN/Inf in layer 1 before ReLU");
    }
    layers[1].ApplyReLu(tempRes2);
    if(HasNanOrInf(tempRes2)){
        throw std::string("NaN/Inf in layer 1 after ReLU");
    }
    std::cout << "Layer size after 1:\t" << tempRes2.size() << std::endl;
    ShowVec(tempRes2);
    // Output layer 
    tempRes = layers[2].Forward(tempRes2);
      if(HasNanOrInf(tempRes)){
        throw std::string("NaN/Inf in layer 2 before ReLU");
    }
    layers[2].ApplySoftmax(tempRes);
    if(HasNanOrInf(tempRes)){
        throw std::string("NaN/Inf in layer 2 after ReLU");
    }
    std::cout << "Layer size after 2:\t" << tempRes.size() << std::endl;
    ShowVec(tempRes);
    return tempRes;
}

bool Classifier::HasNanOrInf(const std::vector<double> &vec) {
    for (double n : vec) if (std::isnan(n) || std::isinf(n)) return true;
    	return false;
}

std::vector<double> Classifier::Backpropagetion(const std::vector<double> &output) {

    auto ShowVec = [](const std::vector<double> &vec){
        for(const auto &n :vec){
            std::cout << n << " ";
        }
        std::cout << std::endl;
    };

    // Output layer
    std::vector<double> tempRes = layers[2].CalculateOutputLayerError(2,output);
    if(HasNanOrInf(tempRes)){
        throw std::string("NaN/Inf in layer 0 before ReLU");
    }
    if(HasNanOrInf(tempRes)){
        throw std::string("NaN/Inf in layer 0 after ReLU");
    }
    std::cout << "Layer size after 0:\t" << tempRes.size() << std::endl;
    ShowVec(tempRes);



    // Hidden layer 2
    std::vector<double> tempRes2 = layers[1].CalculateHiddenLayerError(tempRes);
    if(HasNanOrInf(tempRes2)){
        throw std::string("NaN/Inf in layer 1 before ReLU");
    }
    if(HasNanOrInf(tempRes2)){
        throw std::string("NaN/Inf in layer 1 after ReLU");
    }
    std::cout << "Layer size after 1:\t" << tempRes2.size() << std::endl;
    ShowVec(tempRes2);


    // Input layer 
    tempRes = layers[0].CalculateHiddenLayerError(tempRes2);
      if(HasNanOrInf(tempRes)){
        throw std::string("NaN/Inf in layer 2 before ReLU");
    }
    if(HasNanOrInf(tempRes)){
        throw std::string("NaN/Inf in layer 2 after ReLU");
    }
    std::cout << "Layer size after 2:\t" << tempRes.size() << std::endl;
    ShowVec(tempRes);
    return tempRes;
}
