
#include <iostream> 
#include <chrono>
//#include "channel.h"
#include "classifier.h"


int main() {
   auto start = std::chrono::high_resolution_clock::now();
try{
    Classifier cl;
    std::vector<double> input(20,3.4);
    std::vector<double>  res = cl.Forward(input);
    std::vector<double> error =  cl.Backpropagetion(res);
    std::cout << "Error size:" << error.size() << std::endl;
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
