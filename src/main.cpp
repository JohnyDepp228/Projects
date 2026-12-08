
#include <algorithm>
#include <iostream> 
#include <chrono>
#include <iterator>
#include <ostream>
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
    std::string datasetPathTrain = "C:/Users/LordMegatron/Desktop/Projects/dataset/fish-vista_split/trainSmall1";
    //std::string datasetPathTrain = "C:/Users/Boss/Desktop/Projects/dataset/fish-vista_split/trainSmall";
    std::string datasetPathTest = "C:/Users/LordMegatron/Desktop/Projects/dataset/fish-vista_split/testSmall1";
    std::vector<DatasetItem> train;
    std::vector<DatasetItem> test;
    rs.ReadAndShuffleTrain(train, datasetPathTrain);
    rs.ReadAndShuffleTrain(test, datasetPathTest);
    std::vector<double> image;
    int epoch = 0;
    std::cout << "Training on " << train.size() << std::endl;
    int answersTarget[2] = {0,0};
    int answersCNN[2] = {0,0};;
    double epochError = 0;
    int correctTrainAnswer = 0;
    int answer;
    while(epoch < 30){
        for(int i = 0; i < train.size();i++){
            image = im.SetImage(train[i].path);
            std::vector<double> output = cn.Forward(image);
            cn.Backpropagetion(output,train[i].targetAnswer);
            answersTarget[train[i].targetAnswer]++;
            //std::cout << "Answer Target:\t" <<  train[i].targetAnswer << std::endl;
            auto res = std::max_element(output.begin(), output.end());
            answer = std::distance(output.begin(), res);
            answersCNN[answer]++;
            std::cout << "Answer target:\t" << train[i].targetAnswer  << std::endl;
            for(const auto &n: output){
                std::cout << n << " ";
            }
            std::cout << std::endl;
            if(answer == train[i].targetAnswer){
                correctTrainAnswer++;
            }
            epochError += cn.GetOutputError(output,train[i].targetAnswer);
            }
            std::cout << "Epoch: " << epoch << "\tLoss:\t" << epochError / train.size() << std::endl;
            epoch++;
                if( (epochError / train.size()) < 0.2){
                    break;
                }
        epochError = 0;
    }
     std::cout << "Procent of correct answers while learn: " << ((double)correctTrainAnswer / (double)train.size()) / 30.0 * 100 << "%" << std::endl;
    std::cout << "Amount of images: " << std::endl;
    std::cout << "0\t" << answersTarget[0] << std::endl;
    std::cout << "1\t" << answersTarget[1] << std::endl;
    std::cout << "Amount of CNN: " << std::endl;
    std::cout << "0\t" << answersCNN[0] << std::endl;
    std::cout << "1\t" << answersCNN[1] << std::endl;
    int correctAnswer = 0;
    int answerCNN;
        for(int i = 0; i < test.size();i++){
            image = im.SetImage(test[i].path);
            std::vector<double> output = cn.Forward(image);
            auto res = std::max_element(output.begin(), output.end());
            answerCNN = std::distance(output.begin(), res);
           // std::cout << "Answer CNN:\t" <<  answerCNN << std::endl;
            //std::cout << "Answer Target:\t" <<  test[i].targetAnswer << std::endl;
            if(answerCNN == test[i].targetAnswer){
                correctAnswer++;
            }
        }
        std::cout << "Procent of correct answers: " << ((double)correctAnswer / (double)test.size()) * 100 << "%" << std::endl;
        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> duration = end - start;
        std::cout << "\nExecution time: " << duration.count() << std::endl;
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
    return 0;
}
