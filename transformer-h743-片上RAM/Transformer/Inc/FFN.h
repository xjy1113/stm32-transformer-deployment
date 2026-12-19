//
// Created by 林益帆 on 2024/6/30.
//

#ifndef RNN_MONOLAYER_FFN_H
#define RNN_MONOLAYER_FFN_H
#include "transformer.h"
void Relu(float** inputmat, sequenceSize inputSize);
void LinearFNN(float** inputmat, sequenceSize inputSize,
               float** outputmat, sequenceSize outputSize,
               float** weight, float* bias);
void PositionWiseFFN(float** inputmat, sequenceSize inputSize,//期望 inputmat 是一个指针数组，每个指针指向一个 float 类型的一维数组，从而可以表示一个二维数组
                     float** outputmat, sequenceSize outputSize,
                     float** weight1, float* bias1,
                     float** weight2, float* bias2,sequenceSize weight1Size);
#endif //RNN_MONOLAYER_FFN_H
