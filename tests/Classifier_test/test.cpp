#include "../src/classifierweight.h"
#include <gtest/gtest.h>
#include <vector>


TEST(ClassifierWeight, UpdateWeights) {
    double LR = 0.01;
    ClassifierWeight weights;
    int neuronsNumber = 9;
    weights.SetNeuronWeightsNumber(neuronsNumber);
    std::vector<double> errors(neuronsNumber,2.0);
    double input = 1.0;
    double target = (LR * errors[0]) * input;
    weights.UpdateWights(errors,input);
    std::vector<double> res = weights.GetNeuronWeights();
    for (size_t i = 0; i < errors.size(); ++i) {
        EXPECT_DOUBLE_EQ(res[i] ,target) << "Mismatch at index " << i;
    }
}