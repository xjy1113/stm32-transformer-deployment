//
// Created by 陈俊舟 on 2023/8/10.
//

#ifndef AI_C_MALLOC_FREE_H
#define AI_C_MALLOC_FREE_H


#include "addnorm.h"
#include<string.h>

void mallocForppptr(float** sequenceSpace,sequenceSize spaceSize);
void freeForppptr(float** sequenceSpace,sequenceSize spaceSize);
void mallocsequence(float** sequencePtr,sequenceSize inputsequenceSize, float sequence[inputsequenceSize.rows][inputsequenceSize.cols]); // 没用上
void mallocsequenceKernel(float** kernel,sequenceSize kernelsize,float convweight[kernelsize.rows][kernelsize.cols]); // 不用释放
void mallocsequenceKernel_Transpose(float ** kernel, sequenceSize kernelsize, float convweight[kernelsize.cols][kernelsize.rows]); //同上但卷积核转置
//void freekernel(float**** imageSpace,imageSize spaceSize);
void printppp(float** out,sequenceSize outsize);
//void printpp(float ** out,imageSize outsize)

#endif //AI_C_MALLOC_FREE_H
