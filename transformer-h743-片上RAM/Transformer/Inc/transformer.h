//
// Created by 林益帆 on 2024/6/29.
//

#ifndef AI_C_CNN_H
#define AI_C_CNN_H
#include "addnorm.h"
#include "malloc_free.h"
#include "FFN.h"
//#include "param.h"
float InvSqrt(float x);
float approx_exp(float x);
float fast_exp(float x);
void matMaxIt(float ** mat,sequenceSize matSize,int * it);
void average_over_time_1(float** input, sequenceSize spaceSize, float** output);
float vectorMultiplication(float* vec1,float* vec2,int len);
void Linear(float** inputmat, sequenceSize inputSize, float** outputmat, sequenceSize outputSize, float** weight) ;
void matmul(float** A, sequenceSize A_size, float** B, sequenceSize B_size, float** C);
void transpose(float** A, sequenceSize A_size, float** B);
void masked_softmax(float* scores, int length, float* softmax_output, int* mask);
void split_matrix(float** matrix, sequenceSize matSize, int num_splits, float*** splits);
void concat_matrix(float*** splits, sequenceSize splitSize, int num_splits, float** output);
void multi_head_attention(float** Q, sequenceSize QSize, float** K, sequenceSize KSize,
                          float** V, sequenceSize VSize, float** output, int num_heads, int d, int* mask,
                          float** W_o);
#endif //AI_C_CNN_H
