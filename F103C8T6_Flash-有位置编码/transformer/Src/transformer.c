//
// Created by 林益帆 on 2024/6/30.
//

#include "transformer.h"
//#include <float.h>
//#include <math.h>
void matMaxIt(float ** mat,sequenceSize matSize,int * it)
{
    float max = mat[0][0];
    for (int i = 0;i < matSize.rows;i++)
        for (int j = 0;j < matSize.cols;j++)

            if(max <= mat[i][j]){
                max = mat[i][j];
                it[0] = i;
                it[1] = j;
            }
}
void average_over_time(uint32_t encoderOutputFlashOffset, sequenceSize spaceSize, 
																float* output,uint32_t outputFlashOffset) {
    // 初始化输出数组为 0
    for (int j = 0; j < spaceSize.cols; ++j) {
        output[j] = 0.0f;
    }
    // 临时缓冲区用于存储每次从 Flash 中读取的单个数据
    float tempValue = 0.0f;
    // 对每一列的数据求平均值
    for (int j = 0; j < spaceSize.cols; ++j) {
        for (int i = 0; i < spaceSize.rows; ++i) {
            // 计算当前要读取的地址，读取列 j 的第 i 个数据
            uint32_t readAddress = encoderOutputFlashOffset + (i * spaceSize.cols + j) * sizeof(float);
            BSP_W25Qx_Read((uint8_t*)&tempValue, readAddress, sizeof(float));
            output[j] += tempValue;
        }
        // 求平均值
        output[j] /= spaceSize.rows;
				// 将计算出的平均值写入 Flash 中
        BSP_W25Qx_Write((uint8_t*)(&output[j]), outputFlashOffset + j * sizeof(float), sizeof(float));
    }

    // 打印平均值
//    printf("Average Over Time Output:\n");
//    for (int j = 0; j < spaceSize.cols; ++j) {
//        printf("%f ", output[j]);
//    }
//    printf("\n\r");
}



/**

float fast_exp(float x)
{
    float sum = 1.0;
    float term = 1.0;
    for (int i = 1; i < 15; ++i) {
        term *= x / i;
        sum += term;
    }
    //printf("term =%f\n",sum);
    return sum;
}
float approx_exp(float x) {
    if (x < 0) {
        return 1.0 / approx_exp(-x);
    } else if (x >= 0 && x < 1) {
        return 1.0 + x * (1.0 + x * (0.5 + x * (1.0 / 6.0)));
    } else if (x >= 1 && x < 2) {
        return 2.0 + x * (2.0 + x * (1.0 + x * (0.5)));
    } else {
        return 3.0 + x * (3.0 + x * (2.0 + x * (1.0)));
    }
}




// 带掩码的 Softmax 函数
void masked_softmax(float* scores, int length, float* softmax_output, int* mask) {
    float max_score = scores[0];
    for (int i = 1; i < length; ++i) {
        if (scores[i] > max_score) {
            max_score = scores[i];
        }
    }
    float sum_exp = 0.0;
    for (int i = 0; i < length; ++i) {
        if (mask == NULL || mask[i] == 0) {
            scores[i] = approx_exp(scores[i] - max_score);
           //scores[i] = fast_exp(scores[i]- max_score );
           // scores[i] = exp(scores[i]- max_score );
        } else {
            scores[i] = 0;
        }
        sum_exp += scores[i];
    }

    for (int i = 0; i < length; ++i) {
        softmax_output[i] = scores[i] / sum_exp;
    }
}
*/
float InvSqrt(float x)
{
    float xhalf = 0.5f*x;
    int i = *(int*)&x; // get bits for floating VALUE
    i = 0x5f375a86- (i>>1); // gives initial guess y0
    x = *(float*)&i; // convert bits BACK to float
    x = x*(1.5f-xhalf*x*x); // Newton step, repeating increases accuracy
    return x;
}
/*// 缩放点积注意力
void scaled_dot_product_attention(float* queries, sequenceSize querySize, float* keys, sequenceSize keySize,
                                  float* values, sequenceSize valueSize, float* output, int d, int* mask) {
    // 创建一个临时缓冲区用于存储一行的 scores
    float* scores = (float*)malloc(keySize.rows * sizeof(float)); // 一行的 scores 0.5KB

    // 创建一个临时缓冲区用于存储加权和的结果
    float* weighted_sum = (float*)malloc(valueSize.cols * sizeof(float));//32字节

    for (int i = 0; i < querySize.rows; ++i) {
        // 初始化 weighted_sum 行
        //memset(weighted_sum, 0, valueSize.cols * sizeof(float));

        // 逐行计算 scores = query[i] * key^T / sqrt(d)
        for (int j = 0; j < keySize.rows; ++j) {
            scores[j] = vectorMultiplication(&queries[i * querySize.cols], &keys[j * keySize.cols], querySize.cols) * InvSqrt(d);
						//printf("score[%d]=%f",j,scores[j]);
        }

        // 激活函数 (ReLU)
        for (int j = 0; j < keySize.rows; ++j) {
            scores[j] = (scores[j] > 0) ? scores[j] : 0;
        }

        // 计算加权和 weighted_sum = scores * values
        for (int k = 0; k < valueSize.cols; ++k) {
								weighted_sum[k] = 0.0f; 
            for (int j = 0; j < keySize.rows; ++j) {
                // values[j * valueSize.cols + k] 访问的是 values 的第 j 行第 k 列
                weighted_sum[k] += scores[j] * values[j * valueSize.cols + k];
            }
        }

        // 将加权和结果存储到输出矩阵中
        for (int k = 0; k < valueSize.cols; ++k) {
            output[i * valueSize.cols + k] = weighted_sum[k];
						//printf("output[%d][%d]=%f",i,k,output[i * valueSize.cols + k]);
        }
    }

    // 释放内存
    free(scores);
    free(weighted_sum);
    printf("scaled_dot_product_attention Over\n\r");
}*/





// 多头注意力机制
void multi_head_attention(uint32_t Q_FlashOffset, uint32_t K_FlashOffset, uint32_t V_FlashOffset,
                          sequenceSize QSize, sequenceSize KSize, sequenceSize VSize,uint32_t concatenated_outputFlashOffset,
                          uint32_t outputFlashOffset, int num_heads, int d, int* mask, uint32_t Wo_baseAddr) {
    int head_dim = QSize.cols / num_heads; // 每个头的维度

    // 为Q矩阵的单行缓冲区分配内存
    float* Q_row_buffer = (float*)malloc(head_dim * sizeof(float)); // 单行Q缓冲区8列-32字节
    float* K_col_buffer = (float*)malloc(head_dim  * sizeof(float)); // 单列K缓冲区8列-32字节
    float* V_col_buffer = (float*)malloc(head_dim  * sizeof(float)); // 单列V缓冲区8列-32字节
    float* head_output_row_buffer = (float*)malloc(head_dim * sizeof(float)); // 单行输出缓冲区8列-32字节
    float* scores = (float*)malloc(KSize.rows * sizeof(float)); // 存储score的缓冲区128列-512字节

    if (!Q_row_buffer || !K_col_buffer || !V_col_buffer || !head_output_row_buffer || !scores) {
        printf("Memory allocation failed\n");
        free(Q_row_buffer);
        free(K_col_buffer);
        free(V_col_buffer);
        free(head_output_row_buffer);
        free(scores);
        return;
    }

    for (int head = 0; head < num_heads; ++head) {
					printf("Head %d\n\r", head);
        for (int i = 0; i < QSize.rows; ++i) {
            // Flash读取Q矩阵的第i行数据
            BSP_W25Qx_Read((uint8_t*)Q_row_buffer, Q_FlashOffset + i * QSize.cols * sizeof(float) + head * head_dim * sizeof(float), head_dim * sizeof(float));

            // 逐列计算score，并更新head_output_row_buffer
            for (int j = 0; j < KSize.rows; ++j) {
                // 从Flash读取K矩阵的第j列数据
                BSP_W25Qx_Read((uint8_t*)K_col_buffer, K_FlashOffset + j * KSize.cols * sizeof(float) + head * head_dim * sizeof(float), head_dim * sizeof(float));            
                // 计算scores[j] = Q_row * K_T_col
                scores[j] = vectorMultiplication(Q_row_buffer, K_col_buffer, head_dim) * InvSqrt(head_dim);
								//printf("score[%d]= %f:\n\r",j, scores[j]);
            }
            // 激活函数 (ReLU)
            for (int j = 0; j < KSize.rows; ++j) {
                scores[j] = (scores[j] > 0) ? scores[j] : 0;
            }
            // 逐列读取V矩阵数据并计算加权和
            for (int k = 0; k < head_dim; ++k) {
                head_output_row_buffer[k] = 0.0f; // 重置head_output_row_buffer[k]
                for (int j = 0; j < KSize.rows; ++j) {
                    // 从Flash读取V矩阵的第j列数据
                    BSP_W25Qx_Read((uint8_t*)V_col_buffer, V_FlashOffset + j * VSize.cols * sizeof(float) + head * head_dim * sizeof(float), head_dim * sizeof(float));

                    // 计算head_output_row_buffer[k] += scores[j] * V_col[k]
                    head_output_row_buffer[k] += scores[j] * V_col_buffer[k];
                }
            }

            // 将head_output_row_buffer结果写入Flash
            BSP_W25Qx_Write((uint8_t*)head_output_row_buffer, concatenated_outputFlashOffset + i * QSize.cols * sizeof(float) + head * head_dim * sizeof(float),head_dim * sizeof(float));
        }
    }

    // 对合并后的矩阵进行线性变换，并将结果写入 Flash
    for (int i = 0; i < QSize.rows; ++i) {
        LinearSingleRow_from_Flash(concatenated_outputFlashOffset + i * QSize.cols * sizeof(float), QSize.cols, Wo_baseAddr, outputFlashOffset + i * QSize.cols * sizeof(float));
    }

    // 释放内存
    free(Q_row_buffer);
    free(K_col_buffer);
    free(V_col_buffer);
    free(head_output_row_buffer);
    free(scores);

    printf("multi_head_attention Over\n\r");
}





float vectorMultiplication(float* vec1,float* vec2,int len){
    float res = 0;
    for (int i = 0; i < len; i++) {
        res += vec1[i] * vec2[i];
    }
    return res;
}

/*全连接
 * */
void LinearSingleRow(float* inputRow, int inputCols, float* outputRow, int outputCols,
                     uint32_t weightBaseAddr, uint32_t flashOffset) {
    // 为权重行分配临时缓冲区
    float* weightRow = (float*) malloc(inputCols * sizeof(float));
    if (weightRow == NULL) {
        printf("Memory allocation failed for weightRow\n");
        return;
    }

    // 逐列计算输出并写入 Flash
    for (int j = 0; j < outputCols; j++) {
        // 从 Flash 中读取第 j 列的权重数据到 weightRow
        BSP_W25Qx_Read((uint8_t*)weightRow, weightBaseAddr + j * inputCols * sizeof(float), inputCols * sizeof(float));
         // 打印调试信息，确认权重行是否正确
//        printf("WeightRow[%d]: ", j);
//        for (int k = 0; k < inputCols; ++k) {
//            printf("%f ", weightRow[k]);
//        }
//        printf("\n");
        // 计算输出值
        outputRow[j] = vectorMultiplication(inputRow, weightRow, inputCols);
        // 将计算结果存储在 outputRow 中
        //printf("Output[%d] = %f\n", j, outputRow[j]);

        // 写入结果到 Flash
        //HAL_Delay(2);  // 等待写入成功
        BSP_W25Qx_Write((uint8_t*)(&outputRow[j]), 0x000000+flashOffset + j * sizeof(float), sizeof(float));
    }

    // 释放权重行的临时缓冲区
    free(weightRow);
}
void LinearSingleRow_from_Flash(uint32_t inputFlashOffset, int inputCols, uint32_t weightBaseAddr, uint32_t outputFlashOffset) {
    float* inputRow = (float*)malloc(inputCols * sizeof(float)); // 临时输入行缓冲区128字节
    float* outputRow = (float*)malloc(inputCols * sizeof(float)); // 临时输出行缓冲区
    float* weightRow = (float*)malloc(inputCols * sizeof(float)); // 临时权重行缓冲区

    if (!inputRow || !outputRow || !weightRow) {
        printf("Memory allocation failed for LinearSingleRow_from_Flash\n");
        free(inputRow);
        free(outputRow);
        free(weightRow);
        return;
    }

    // 从Flash读取输入行数据
    BSP_W25Qx_Read((uint8_t*)inputRow, inputFlashOffset, inputCols * sizeof(float));

    // 逐列计算输出并写入Flash
    for (int j = 0; j < inputCols; j++) {
        BSP_W25Qx_Read((uint8_t*)weightRow, weightBaseAddr + j * inputCols * sizeof(float), inputCols * sizeof(float));
        outputRow[j] = vectorMultiplication(inputRow, weightRow, inputCols);
    }

    BSP_W25Qx_Write((uint8_t*)outputRow, outputFlashOffset, inputCols * sizeof(float));

    free(inputRow);
    free(outputRow);
    free(weightRow);
}

