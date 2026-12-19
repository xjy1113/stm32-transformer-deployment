

#include "addnorm.h"
#include "transformer.h"

void layernorm(float** input, sequenceSize inputSize, float** output,
               float* gamma, float* beta, float eps) {
    // 计算均值
    for (int i = 0; i < inputSize.rows; ++i) {
        float mean = 0.0;
        for (int j = 0; j < inputSize.cols; ++j) {
            mean += input[i][j];
        }
        mean /= inputSize.cols;

        // 计算方差
        float variance = 0.0;
        for (int j = 0; j < inputSize.cols; ++j) {
            variance += (input[i][j] - mean)*(input[i][j] - mean);
        }
        variance /= inputSize.cols;

        // 标准差
        //float std_dev = sqrt(variance + eps);
        float std_dev=InvSqrt(variance + eps);//  1/sqrt
        // 归一化
        for (int j = 0; j < inputSize.cols; ++j) {
            output[i][j] = (input[i][j] - mean) * std_dev;
        }

        // 应用权重和偏置
        if (gamma != NULL && beta != NULL) {
            for (int j = 0; j < inputSize.cols; ++j) {
                output[i][j] = output[i][j] * gamma[j] + beta[j];
            }
        }
    }
}

// Addnorm 函数，基于 Layernorm 的输出和残差连接
void addnorm(float** input_data, sequenceSize inputSize, float** residual,
             float** output, float* gamma, float* beta, float eps) {
    // Layernorm 操作
		//printf("layernorm_input_malloc\r\n");
    float** layernorm_input = (float**)malloc(inputSize.rows * sizeof(float*));
    for (int i = 0; i < inputSize.rows; ++i) {
        layernorm_input[i] = (float*)malloc(inputSize.cols * sizeof(float));
    }

    // Addnorm 操作：output = normalized_output + residual
    for (int i = 0; i < inputSize.rows; ++i) {
        for (int j = 0; j < inputSize.cols; ++j) {
            layernorm_input[i][j] = input_data[i][j] + residual[i][j];
        }
    }
    layernorm(layernorm_input, inputSize, output, gamma, beta, eps);
    //printf("Addnorm-output (C version):\r\n");
//    for (int i = 0; i <  inputSize.rows; ++i) {
//        for (int j = 0; j <  inputSize.cols; ++j) {
//            printf("%f ", output[i][j]);
//        }
//        printf("\n");
//    }
    // 释放内存
		//printf("layernorm_input_free\r\n");
    for (int i = 0; i < inputSize.rows; ++i) {
        free(layernorm_input[i]);
    }
    free(layernorm_input);
}
