#include "classifier.h"
#include "classifierlayer.h"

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
        throw std::string("NaN/Inf in layer 0 before ReLU");
    }
    layers[0].ApplyReLu(tempRes);
    if(HasNanOrInf(tempRes)){
        throw std::string("NaN/Inf in layer 0 after ReLU");
    }
    
   
    // Hidden layer 1
    std::vector<double> tempRes2 = layers[1].Forward(tempRes);
    if(HasNanOrInf(tempRes2)){
        throw std::string("NaN/Inf in layer 1 before ReLU");
    }
    layers[1].ApplyReLu(tempRes2);
    if(HasNanOrInf(tempRes2)){
        throw std::string("NaN/Inf in layer 1 after ReLU");
    }
    
    // Output layer 
    tempRes = layers[2].Forward(tempRes2);
      if(HasNanOrInf(tempRes)){
        throw std::string("NaN/Inf in layer 2 before ReLU");
    }
    layers[2].ApplySoftmax(tempRes);
    if(HasNanOrInf(tempRes)){
        throw std::string("NaN/Inf in layer 2 after ReLU");
    }

    tempRes2 = layers[3].Forward(tempRes);
    layers[3].ApplySoftmax(tempRes2);
    if(HasNanOrInf(tempRes2)){
        throw std::string("NaN/Inf in layer 2 after ReLU");
    }
   
    return tempRes2;
}

bool Classifier::HasNanOrInf(const std::vector<double> &vec) {
    for (double n : vec) if (std::isnan(n) || std::isinf(n)) return true;
    	return false;
}

std::vector<double> Classifier::Backpropagetion(const std::vector<double> &output) {

    std::vector<double> outputError = layers[3].CalculateOutputLayerError(2,output);
    if(HasNanOrInf(outputError)){
        throw std::string("Output Errors has inf/Nan");
    }
    std::vector<double> hiddenLayer3 = layers[3].CalculateHiddenLayerError(outputError, layers[2].GetBeforeReLu());
    if(HasNanOrInf(hiddenLayer3)){
        throw std::string("hiddenLayer3 Errors has inf/Nan");
    }
    std::vector<double> hiddenLayer2 = layers[2].CalculateHiddenLayerError(hiddenLayer3, layers[1].GetBeforeReLu());
    if(HasNanOrInf(hiddenLayer2)){
        throw std::string("hiddenLayer2 Errors has inf/Nan");
    }
    std::vector<double> hiddenLayer1 = layers[1].CalculateHiddenLayerError(hiddenLayer2, layers[0].GetBeforeReLu());
    if(HasNanOrInf(hiddenLayer1)){
        throw std::string("hiddenLayer1 Errors has inf/Nan");
    }
    std::vector<double> inputError = layers[0].CalculateInputLayerError(hiddenLayer1);
    if(HasNanOrInf(inputError)){
        throw std::string("InputError Errors has inf/Nan");
    }
    layers[3].Backpropagetion(outputError);

    layers[2].Backpropagetion(hiddenLayer3);

    layers[1].Backpropagetion(hiddenLayer2);

    layers[0].Backpropagetion(hiddenLayer1);

  
    
    return inputError;
}
