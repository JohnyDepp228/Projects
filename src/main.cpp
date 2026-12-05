
#include <iostream> 
#include <chrono>
#include "cnn.h"


int main() {
   auto start = std::chrono::high_resolution_clock::now();
try{
    CNN cn;
    std::vector<double> image(256,1.3);
    std::vector<double> output = cn.Forward(image);
    std::cout << output.size() << std::endl;
    cn.Backpropagetion(output);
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
