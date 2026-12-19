//
// Created by linyifan on 2024/6/30.
//

#include "FFN.h"
//#include "addnorm.h"
//#include "transformer.h"
// ReLU 激活函数
void Relu(float** inputmat, sequenceSize inputSize)
{
    //printf("ReluActivation Begin\r\n");
    for (int i = 0;i < inputSize.rows;i++)
        for (int j = 0;j < inputSize.cols;j++) {
            inputmat[i][j] = (inputmat[i][j]>0)?inputmat[i][j]:0; // 大于0保持不变，小于0设置为0
            // printf("%f\t",inputmat[i][j]);
        }
    //printf("ReluActivation Over\r\n");
}
//float vectorMultiplication(float* vec1,float* vec2,int len){
//    float res = 0;
//    for (int i = 0; i < len; i++) {
//        res += vec1[i] * vec2[i];
//    }
//    return res;
//}
// PositionWiseFFN 网络
// 全连接层（带偏置）
void LinearFNN(float** inputmat, sequenceSize inputSize,
               float** outputmat, sequenceSize outputSize,
               float** weight, float* bias) {
    for (int i = 0; i < inputSize.rows; i++) {
        for (int j = 0; j < outputSize.cols; j++) {
            outputmat[i][j] = vectorMultiplication(inputmat[i], weight[j], inputSize.cols) + bias[j];
        }
    }
}
// PositionWiseFFN函数封装
void PositionWiseFFN(float** inputmat, sequenceSize inputSize,//期望 inputmat 是一个指针数组，每个指针指向一个 float 类型的一维数组，从而可以表示一个二维数组
                     float** outputmat, sequenceSize outputSize,
                     float** weight1, float* bias1,
                     float** weight2, float* bias2,sequenceSize weight1Size) {
    // 第一层全连接    分配第一层线性变换的输出空间
		//printf("FFNlinear1_output_malloc\r\n");
    float** linear1_output = (float**)malloc(inputSize.rows * sizeof(float*));
    for (int i = 0; i < inputSize.rows; i++) {
        linear1_output[i] = (float*)malloc(weight1Size.rows * sizeof(float));//weigh1（4，5），这是未转置
    }//本来写成weight1Size.clos，linear1_output（3，4），因为weigh转置了，所以要写成weight1Size.rows
    LinearFNN(inputmat, inputSize, linear1_output, (sequenceSize){inputSize.rows,weight1Size.rows}, weight1, bias1);
    //printf("FFNlinear1_output:\r\n");
//    for (int i = 0; i < inputSize.rows; i++) {
//        for (int j = 0; j < weight1Size.rows; j++) {
//            printf("%.4f\t", linear1_output[i][j]);
//        }
//        printf("\n");
//    }
    Relu(linear1_output, (sequenceSize){inputSize.rows,weight1Size.rows});
    //printf("Relu_output:\r\n");
//    for (int i = 0; i < inputSize.rows; i++) {
//        for (int j = 0; j < weight1Size.rows; j++) {
//            printf("%.4f\t", linear1_output[i][j]);
//        }
//        printf("\n");
//    }
    // 第二层全连接
    LinearFNN(linear1_output, (sequenceSize){inputSize.rows,weight1Size.rows}, outputmat,  outputSize, weight2, bias2);
		//printf("FFNlinear1_output_free\r\n");
    // 释放第一层线性变换的输出空间
    for (int i = 0; i < inputSize.rows; i++) {
        free(linear1_output[i]);
    }
    free(linear1_output);
}
