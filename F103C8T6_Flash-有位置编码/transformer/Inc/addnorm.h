//
// Created by 陈俊舟 on 2023/8/10.
//

#ifndef AI_C_MAT_H
#define AI_C_MAT_H

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

typedef struct {
    int rows;
    int cols;
} sequenceSize;
void layernorm(float** input, sequenceSize inputSize, float** output,
               float* gamma, float* beta, float eps);
void addnorm_from_flash(uint32_t outputFlashOffset, sequenceSize inputSize, uint32_t residualFlashOffset,
                        float* gamma, float* beta, float eps,uint32_t addnormOutputFlashOffset);


#endif //AI_C_MAT_H
