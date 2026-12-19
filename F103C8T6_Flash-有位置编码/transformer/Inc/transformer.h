//
// Created by 林益帆 on 2024/6/29.
//

#ifndef AI_C_CNN_H
#define AI_C_CNN_H
#include "addnorm.h"
#include "malloc_free.h"
#include "FFN.h"
#include "spi.h"
//#include "param.h"
float InvSqrt(float x);
//float approx_exp(float x);
//float fast_exp(float x);
void matMaxIt(float ** mat,sequenceSize matSize,int * it);
void average_over_time(uint32_t encoderOutputFlashOffset, sequenceSize spaceSize, float* output,uint32_t outputFlashOffset);
float vectorMultiplication(float* vec1,float* vec2,int len);
void LinearSingleRow(float* inputRow, int inputCols, float* outputRow, int outputCols,
                     uint32_t weightBaseAddr, uint32_t flashOffset);
void LinearSingleRow_from_Flash(uint32_t inputFlashOffset, int inputCols, uint32_t weightBaseAddr, uint32_t outputFlashOffset);
//void masked_softmax(float* scores, int length, float* softmax_output, int* mask);
//void split_matrix(float** matrix, sequenceSize matSize, int num_splits, float*** splits);
//void concat_matrix(float*** splits, sequenceSize splitSize, int num_splits, float** output);
void multi_head_attention(uint32_t Q_FlashOffset, uint32_t K_FlashOffset, uint32_t V_FlashOffset,
                          sequenceSize QSize, sequenceSize KSize, sequenceSize VSize,uint32_t concatenated_outputFlashOffset,
                           uint32_t outputFlashOffset,int num_heads, int d, int* mask, uint32_t Wo_baseAddr);
#endif 
