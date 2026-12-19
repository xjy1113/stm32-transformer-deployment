//
// Created by linyifan on 2024/6/30.
//

#include "FFN.h"
#include "param.h"
//#include "addnorm.h"
//#include "transformer.h"
// ReLU 激活函数
void Relu(float** inputmat, sequenceSize inputSize)
{
    printf("ReluActivation Begin\r\n");
    for (int i = 0;i < inputSize.rows;i++)
        for (int j = 0;j < inputSize.cols;j++) {
            inputmat[i][j] = (inputmat[i][j]>0)?inputmat[i][j]:0; // 大于0保持不变，小于0设置为0
            // printf("%f\t",inputmat[i][j]);
        }
    printf("ReluActivation Over\r\n");
}

void LinearFNN_from_flash(float* inputRow, int inputCols, float* outputRow, int outputCols,
                          uint32_t weightBaseAddr, float* bias) {
    // 为权重行分配临时缓冲区
    float* weightRow = (float*)malloc(inputCols * sizeof(float));
    if (weightRow == NULL) {
        printf("Memory allocation failed for weightRow\n");
        return;
    }
    // 逐列计算输出
    for (int j = 0; j < outputCols; j++) {//转置后:(64，32)
        // 从 Flash 中读取第 j 列的权重数据到 weightRow
        BSP_W25Qx_Read((uint8_t*)weightRow, weightBaseAddr + j * inputCols * sizeof(float), inputCols * sizeof(float));       
        // 计算输出值
        outputRow[j] = vectorMultiplication(inputRow, weightRow, inputCols) + bias[j];
    }

    // 释放权重行的临时缓冲区
    free(weightRow);
}

// PositionWiseFFN函数
void PositionWiseFFN_from_flash(uint32_t inputFlashOffset, sequenceSize inputSize,
                                uint32_t outputFlashOffset, sequenceSize outputSize,
                                uint32_t weight1FlashOffset, uint32_t bias1FlashOffset,
                                uint32_t weight2FlashOffset, uint32_t bias2FlashOffset) {
    // 临时存储从 Flash 读取的输入行数据
    float* inputRow = (float*)malloc(inputSize.cols * sizeof(float));//32列 128字节
    if (inputRow == NULL) {
        printf("Memory allocation failed for inputRow\n");
        return;
    }

    // 临时存储第一层线性变换的输出
    float* linear1_output_row = (float*)malloc(ffn_dense1_col * sizeof(float));//64列  256字节
    if (linear1_output_row == NULL) {
        printf("Memory allocation failed for linear1_output_row\n");
        free(inputRow);
        return;
    }

    // 临时存储第二层线性变换的输出
    float* outputRow = (float*)malloc(outputSize.cols * sizeof(float));//32列 128字节
    if (outputRow == NULL) {
        printf("Memory allocation failed for outputRow\n");
        free(inputRow);
        free(linear1_output_row);
        return;
    }

    // 临时存储偏置
    float* bias1 = (float*)malloc(ffn_dense1_col * sizeof(float));//64列  256字节
    float* bias2 = (float*)malloc(outputSize.cols * sizeof(float));//32列 128字节
    BSP_W25Qx_Read((uint8_t*)bias1, bias1FlashOffset, ffn_dense1_col * sizeof(float));
    BSP_W25Qx_Read((uint8_t*)bias2, bias2FlashOffset, outputSize.cols * sizeof(float));

    for (int i = 0; i < inputSize.rows; ++i) {
        // 从 Flash 中读取输入行数据
        BSP_W25Qx_Read((uint8_t*)inputRow, inputFlashOffset + i * inputSize.cols * sizeof(float), inputSize.cols * sizeof(float));

        // 第一层 FFN 计算并应用 ReLU
        LinearFNN_from_flash(inputRow, inputSize.cols, linear1_output_row, ffn_dense1_col, weight1FlashOffset, bias1);
        for (int j = 0; j < ffn_dense1_col; j++) {
            linear1_output_row[j] = (linear1_output_row[j] > 0) ? linear1_output_row[j] : 0;  // ReLU
        }

        // 第二层 FFN 计算
        LinearFNN_from_flash(linear1_output_row, ffn_dense1_col, outputRow, outputSize.cols, weight2FlashOffset, bias2);

        // 将输出结果写入 Flash
        BSP_W25Qx_Write((uint8_t*)outputRow, outputFlashOffset + i * outputSize.cols * sizeof(float), outputSize.cols * sizeof(float));
				 // 打印输出结果
//        printf("FFN Output Row %d: ", i);
//        for (int k = 0; k < outputSize.cols; ++k) {
//            printf("%f ", outputRow[k]);
//        }
//        printf("\n");
    }

    // 释放内存
    free(inputRow);
    free(linear1_output_row);
    free(outputRow);
    free(bias1);
    free(bias2);
}
void Linear_from_flash(uint32_t inputFlashOffset, sequenceSize inputSize,
                                uint32_t outputFlashOffset, sequenceSize outputSize,
                                uint32_t weight1FlashOffset, uint32_t bias1FlashOffset
                                ) {
    // 临时存储从 Flash 读取的输入行数据
    float* inputRow = (float*)malloc(inputSize.cols * sizeof(float));//32列 128字节
    if (inputRow == NULL) {
        printf("Memory allocation failed for inputRow\n");
        return;
    }

    // 临时存储第一层线性变换的输出
    float* linear_output_row = (float*)malloc(outputSize.cols * sizeof(float));//32列  128字节
    if (linear_output_row == NULL) {
        printf("Memory allocation failed for linear1_output_row\n");
        free(inputRow);
        return;
    }

    // 临时存储偏置
    float* bias1 = (float*)malloc(outputSize.cols * sizeof(float));//32列  128字节

    BSP_W25Qx_Read((uint8_t*)bias1, bias1FlashOffset, outputSize.cols * sizeof(float));

    for (int i = 0; i < inputSize.rows; ++i) {
        // 从 Flash 中读取输入行数据
        BSP_W25Qx_Read((uint8_t*)inputRow, inputFlashOffset + i * inputSize.cols * sizeof(float), inputSize.cols * sizeof(float));

        // 
        LinearFNN_from_flash(inputRow, inputSize.cols, linear_output_row, outputSize.cols, weight1FlashOffset, bias1);

        // 将输出结果写入 Flash
				//HAL_Delay(10);
        BSP_W25Qx_Write((uint8_t*)linear_output_row, outputFlashOffset + i * outputSize.cols * sizeof(float), outputSize.cols * sizeof(float));
				
				 // 打印输出结果
//        printf("FFN Output Row %d: ", i);
//        for (int k = 0; k < outputSize.cols; ++k) {
//            printf("%f ", outputRow[k]);
//        }
//        printf("\n");
    }

    // 释放内存
    free(inputRow);
    free(linear_output_row);
    free(bias1);
}
