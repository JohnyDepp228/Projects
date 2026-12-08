
#include <algorithm>
#include <iostream> 
#include <chrono>
#include <iterator>
#include "cnn.h"
#include "readandshuffle.h"
#include "image.h"

double RandValue(double leftBorder,double rightBorder) {
    std::random_device rd;
    std::mt19937 gen(rd());
	std::uniform_real_distribution<double> dis(leftBorder, rightBorder);
	return dis(gen);
}

void FillImage(std::vector<double> &image) {
    for(auto &f : image){
        f = RandValue(-1.0, 1.0);
    }
}

int main() {
   auto start = std::chrono::high_resolution_clock::now();
try{
    CNN cn;
    ReadAndShuffle rs;
    Image im;
    //std::string datasetPathTrain = "C:/Users/LordMegatron/Desktop/Projects/dataset/fish-vista_split/trainSmall";
    std::string datasetPathTrain = "C:/Users/Boss/Desktop/Projects/dataset/fish-vista_split/trainSmall";
    std::string datasetPathTest = "C:/Users/Boss/Desktop/Projects/dataset/fish-vista_split/testSmall";
    std::vector<DatasetItem> train;
    std::vector<DatasetItem> test;
    rs.ReadAndShuffleTrain(train, datasetPathTrain);
    rs.ReadAndShuffleTrain(test, datasetPathTest);
    std::vector<double> image;
    int epoch = 0;
    std::cout << "Training on " << train.size() << std::endl;
   // exit(1);
   double epochError = 0;
    while(epoch < 5){
        epochError = 0;
        for(int i = 0; i < train.size();i++){
            image = im.SetImage(train[i].path);
            std::vector<double> output = cn.Forward(image);
            cn.Backpropagetion(output,train[i].targetAnswer);
            std::cout << "Answer Target:\t" <<  train[i].targetAnswer << std::endl;
            auto res = std::max_element(output.begin(), output.end());
            std::cout << "Answer CNN:\t" <<  std::distance(output.begin(), res) << std::endl;
            std::cout << "\tLoss:\t" <<  cn.GetOutputError(output,train[i].targetAnswer) << std::endl;
            epochError += cn.GetOutputError(output,train[i].targetAnswer);
            }
        }
        std::cout << "Epoch: " << epoch << "\tLoss:\t" << epochError / train.size() << std::endl;
        epoch++;

        for(int i = 0; i < train.size();i++){
            image = im.SetImage(test[i].path);
            std::vector<double> output = cn.Forward(image);
            auto res = std::max_element(output.begin(), output.end());
            std::cout << "Answer CNN:\t" <<  std::distance(output.begin(), res) << std::endl;
            std::cout << "Answer Target:\t" <<  test[i].targetAnswer << std::endl;
        }
    }
   
catch(std::string &msg){
        std::cout << msg;
    }
catch(std::exception& e){
    std::cout << e.what();
}
catch(...){
        std::cout << "nn";
    }
    auto end = std::chrono::high_resolution_clock::now();
std::chrono::duration<double> duration = end - start;
std::cout << "\nExecution time: " << duration.count() << std::endl;
    return 0;
}
