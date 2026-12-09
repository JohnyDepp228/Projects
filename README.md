# VGG(Visual Geometry Group) 2014 года. 

# Plan 

## Filters
- [x] Filters slide 

- [x] Filters init

- [x] Biases init / getters / setters

- [x] Learning

### Maps of signs

- [x] GeLu 

- [x] GMP 

- [x] Pooling

- [x] Map of errors for prev layer

### Channels 

- [x] Padding & Stride logic

- [x] Combine Filters + Maps of signs (Forward)

- [x] Conv Backward (Расчет градиентов фильтров dW и сдвигов db)

- [x] Input error pass to convolution layer (dx для предыдущего слоя)

- [x] GMP spreading after fullyconnected layer

## Classifier

- [x] Flatten layer (Maps to 1D Vector)

- [x] FC Weights & Biases Init

- [x] Forward with 1 layer

- [x] Classifier forward with several layers

- [x] Softmax / ReLu activation 

- [x] Backpropagation (FC layer gradients)

- [x] Bias Update

## Loss & Training

- [x] Cross-Entropy Loss (Прямой ход и градиент)

- [x] Optimizer (SGD / Adam)

- [x] Train Loop (Эпохи)

- [x] Start work with small dataset 3 classes and 50 images for each class

## Tests

### Convulation layers
- [x] FilterClassTests.FilterSlideSize

- [x] FilterClassTests.FilterSlideValues

- [x] MapClassTests.PooledMapSize

- [x] MapClassTests.PooledMapValues

- [x] MapClassTests.PooledMapValuesIdx

- [x] MapClassTests.GMP

- [x] Forward.MapSizeOF16AfterForward

- [x] Forward.MapSizeOF32AfterForward

- [x] Forward.MapSizeOF32After2Forward

- [x] ActivateFunction.GeLu

- [x] ActivateFunction.GeLuNegative

- [x] ActivateFunction.GeLuZero

- [x] Overrided operator in maps

- [x] FindMapForLearning in

- [x] FindMapForPrevLayer(Filters)

- [x] Padding(Filters)

- [x] Channel forward 

- [x] Conv Backward (Расчет градиентов фильтров dW и сдвигов db)

- [x] Input error pass to convolution layer (dx для предыдущего слоя)

- [x] Backpropagation (FC layer gradients)


### Classifier

- [x] Classifier ReLu

- [x] Classifier Softmax

- [x] Classifier forward with one layer

- [x] Classifier forward with several layers





## Classifier struct 


Layer -> std::vector<double> layer

layerWeights -> std::vector<ClassifierWeights> weights(nextLayer.size());

weights.SetNeuronWeightsNumber(currentLayer.size());

(0)

        (0)

(1)

        (1)

(2)

00,01  - Веса если хранить матрицей 

10,11

20,21

00,01,10,11,20,21 - Веса если хранить вектором 

Idx = currentLayerNeuronIdx * nextLayerSize + nextLayerNeuronIdx 

Пример:

нейрон под индексом 01(если смотреть через матрицу) и под 1(если смотреть через вектор) то 

0 * 2 + 1 = 1 что эквивалентно 01


## Learning tests

dataset-> 2 classes 
time: 316 sec 
accuracy: 90% 
image 32 x 32
30 epoch 

dataset -> 3 classes 
time: 423 sec
accuracy: 92% 
image 32 x 32 
34 epoch 

