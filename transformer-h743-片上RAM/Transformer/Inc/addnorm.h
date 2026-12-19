//
// Created by 陈俊舟 on 2023/8/10.
//

#ifndef AI_C_MAT_H
#define AI_C_MAT_H

#include <stdio.h>
#include <stdlib.h>
typedef struct {
    int rows;
    int cols;
} sequenceSize;
void layernorm(float** input, sequenceSize inputSize, float** output,
               float* gamma, float* beta, float eps);
void addnorm(float** input_data, sequenceSize inputSize, float** residual,
             float** output, float* gamma, float* beta, float eps);


#endif //AI_C_MAT_H
