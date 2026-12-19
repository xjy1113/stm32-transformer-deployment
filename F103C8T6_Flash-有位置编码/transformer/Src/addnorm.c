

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
/*void addnorm(float** input_data, sequenceSize inputSize, float** residual,
             float** output, float* gamma, float* beta, float eps) {
    // Layernorm 操作
		printf("layernorm_input_malloc\r\n");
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
    printf("Addnorm-output (C version):\r\n");
//    for (int i = 0; i <  inputSize.rows; ++i) {
//        for (int j = 0; j <  inputSize.cols; ++j) {
//            printf("%f ", output[i][j]);
//        }
//        printf("\n");
//    }
    // 释放内存
		printf("layernorm_input_free\r\n");
    for (int i = 0; i < inputSize.rows; ++i) {
        free(layernorm_input[i]);
    }
    free(layernorm_input);
}*/
void addnorm_from_flash(uint32_t outputFlashOffset, sequenceSize inputSize, uint32_t residualFlashOffset,
                        float* gamma, float* beta, float eps,uint32_t addnormOutputFlashOffset) {
    
    //printf("Addnorm_from_flash\n\r");
    
    // 临时存储从 Flash 读取的 attn_out 行数据
    float* attn_out_row = (float*)malloc(inputSize.cols * sizeof(float));//128字节
    if (attn_out_row == NULL) {
        printf("Memory allocation failed for attn_out_row\n");
        return;
    }

    // 临时存储从 Flash 读取的 residual 行数据
    float* residual_row = (float*)malloc(inputSize.cols * sizeof(float));//128字节
    if (residual_row == NULL) {
        printf("Memory allocation failed for residual_row\n");
        free(attn_out_row);
        return;
    }

    // 临时存储 layernorm 的输出
    float* layernorm_output_row = (float*)malloc(inputSize.cols * sizeof(float));
    if (layernorm_output_row == NULL) {
        printf("Memory allocation failed for layernorm_output_row\n");
        free(attn_out_row);
        free(residual_row);
        return;
    }

    // 逐行读取 Flash 中的 attn_out 和 residual，并进行 Add & Norm 操作
    for (int i = 0; i < inputSize.rows; ++i) {
        // 从 Flash 中读取 attn_out 行数据
        BSP_W25Qx_Read((uint8_t*)attn_out_row, outputFlashOffset + i * inputSize.cols * sizeof(float), inputSize.cols * sizeof(float));

        // 从 Flash 中读取 residual 行数据
        BSP_W25Qx_Read((uint8_t*)residual_row, residualFlashOffset + i * inputSize.cols * sizeof(float), inputSize.cols * sizeof(float));

        // 进行 Add 操作并存储到 layernorm_output_row
        for (int j = 0; j < inputSize.cols; ++j) {
            layernorm_output_row[j] = attn_out_row[j] + residual_row[j];
        }

        // 进行 LayerNorm 操作
        layernorm(&layernorm_output_row, (sequenceSize){1, inputSize.cols}, &layernorm_output_row, gamma, beta, eps);
				// 将结果写入 Flash
       BSP_W25Qx_Write((uint8_t*)layernorm_output_row, addnormOutputFlashOffset + i * inputSize.cols * sizeof(float), inputSize.cols * sizeof(float));
        // 打印结果（调试用）
//        printf("Addnorm_output_row[%d]: ", i);
//        for (int j = 0; j < inputSize.cols; ++j) {
//            printf("%f ", layernorm_output_row[j]);
//        }
//        printf("\n");
    }

    // 释放内存
    free(attn_out_row);
    free(residual_row);
    free(layernorm_output_row);
}


