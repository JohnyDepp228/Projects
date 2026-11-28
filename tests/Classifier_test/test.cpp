#include "../src/classifierweight.h"
#include "../src/classifierlayer.h"
#include <gtest/gtest.h>
#include <vector>
#include <string>

TEST(ClassifierWeight, UpdateWeights) {
    double LR = 0.01;
    ClassifierWeight weights;
    int neuronsNumber = 9;
    weights.SetNeuronWeightsNumber(neuronsNumber);
    std::vector<double> errors(neuronsNumber,2.0);
    double input = 1.0;
    std::vector<double> target(neuronsNumber);
    std::vector<double> weightLayer = weights.GetNeuronWeights();
    for(int i = 0;i < neuronsNumber;i++){
        target[i] = weightLayer[i] + (LR * errors[0]) * input;
    }
    weights.UpdateWights(errors,input);
    std::vector<double> res = weights.GetNeuronWeights();
    for (size_t i = 0; i < errors.size(); ++i) {
        EXPECT_DOUBLE_EQ(res[i] ,target[i]) << "Mismatch at index " << i;
    }
}

TEST(ClassifierLayer, OutputSizeForward) {
    ClassifierLayer layer;
    int currentLayer = 3;
    int nextLayer = 2;
    std::vector<double> input(currentLayer,1.0);
    layer.SetWeightsSize(currentLayer,nextLayer);
    try{
        std::vector<double> res = layer.Forward(input);
        std::vector<double> target(nextLayer,0.9);
        ASSERT_EQ(res.size(), nextLayer);
        for (size_t i = 0; i < nextLayer; ++i) {
            EXPECT_DOUBLE_EQ(res[i] ,target[i]) << "Mismatch at index " << i;
        }
    }
    catch(std::string &msg){
        FAIL() << msg;
    }
}

TEST(ActivateFunction,ReLu){
    ClassifierLayer layer;

    double dataTest1 = -0.1;
    double targetTest1 = 0.0;
    double dataTest2 = 0.1;
    double targetTest2 = 0.1;
    double res1 = layer.ReLu(dataTest1);
    double res2 = layer.ReLu(dataTest2);
    ASSERT_EQ(res1, targetTest1);
    ASSERT_EQ(res2, targetTest2);
}

TEST(ActivateFunction,Softmax){
    ClassifierLayer layer;

    std::vector<double> output({0.3,0.6,0.1});

    std::vector<double> target({0.315598,0.426012,0.25839});

    layer.ApplySoftmax(output);

    for (size_t i = 0; i < output.size(); ++i) {
        EXPECT_NEAR(output[i] ,target[i],0.00001) << "Mismatch at index " << i;
    }
}