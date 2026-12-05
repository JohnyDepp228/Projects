#include "cnn.h"

CNN::CNN()
{
    this->channels.resize(this->channelsNum);
    int size = 10;
    for(int i = 0;  i < this->channelsNum; i ++){
        channels[i].SetSize(size);
        size*= 2;
    }
}

CNN::~CNN()
{

}
std::vector<double> CNN::Forward(const std::vector<double> &image) {
    std::vector<Maps> map(1);
    map[0].SetMap(image);
    for(int i = 0;i < this->channelsNum - 1;i++){
        map = channels[i].Forward(map);
        std::cout << "Channel " << i << " map size " << map[0].GetMapOfSigns().size() << std::endl;
    }
    map = channels[this->channelsNum - 1].Forward(map);
    std::cout << "Channel " << this->channelsNum - 1 << " map size " << map[0].GetMapOfSigns().size() << std::endl;
    std::vector<double> input =  channels[this->channelsNum - 1].GMPClassifier();
    cl.Forward(input);
    return cl.Forward(input);
}

void CNN::Backpropagetion(const std::vector<double> &output) {
     std::vector<double> flatError = cl.Backpropagetion(output); 
    
    // Количество карт ошибок должно строго совпадать с количеством фильтров 
    // в последнем канале сети (размер flatError равен 20)
    size_t numMaps = flatError.size(); 
    
    std::vector<Maps> errorMaps(numMaps);
    
    // Для каждого фильтра создаем свою карту ошибок, 
    // внутри которой лежит вектор из ОДНОГО элемента (размер 1)
    for(size_t m = 0; m < numMaps; m++) {
        std::vector<double> singleError = { flatError[m], flatError[m], flatError[m], flatError[m] };
        errorMaps[m].SetErrorMap(singleError); 
    }
    
    // Передаем массив из 20 карт в каналы
    std::vector<Maps> map = errorMaps;
    for(int i = this->channelsNum - 1; i >= 0; i--) {
        std::cout << "Start backprop on layer " << i << std::endl;
        map = channels[i].Backpropagetion(map);
        std::cout << "In channel " << i << " size is " << map.size() << std::endl;
    }
}
