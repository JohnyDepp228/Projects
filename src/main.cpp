
#include <algorithm>
#include <iostream> 
#include <chrono>
#include <iterator>
#include "cnn.h"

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
    
    std::vector<double> image(256);
    FillImage(image);
    for(int i =0; i < 115;i++){
        std::cout << "Forward: " << i << std::endl;
        std::vector<double> output = cn.Forward(image);
        auto res=  std::max_element(output.begin(), output.end());
        std::cout << "Answer: " << std::distance(output.begin(),res);
        cn.Backpropagetion(output,2);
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
