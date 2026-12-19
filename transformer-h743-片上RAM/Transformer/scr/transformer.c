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
void average_over_time_1(float** input, sequenceSize spaceSize, float** output) {
    for (int j = 0; j < spaceSize.cols; ++j) {  // 对每列进行平均
        output[0][j] = 0.0;
        for (int i = 0; i < spaceSize.rows; ++i) {   // 对当前列的所有行求和
            output[0][j] += input[i][j];
        }
        output[0][j] /= spaceSize.rows;  // 求平均值
    }
}
void matmul(float** A, sequenceSize A_size, float** B, sequenceSize B_size, float** C) {
    for (int i = 0; i < A_size.rows; ++i) {
        for (int j = 0; j < B_size.cols; ++j) {
            C[i][j] = 0;
            for (int k = 0; k < A_size.cols; ++k) {
                C[i][j] += A[i][k] * B[k][j];//行乘以列
                //printf("A[%d][%d]=%f, B[%d][%d]=%f, C[%d][%d]=%f\n", i, k, A[i][k], k, j, B[k][j], i, j, C[i][j]);
            }
        }
    }
}
// 矩阵转置
void transpose(float** A, sequenceSize A_size, float** B) {
    for (int i = 0; i < A_size.rows; ++i) {
        for (int j = 0; j < A_size.cols; ++j) {
            B[j][i] = A[i][j];
        }
    }
}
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
float InvSqrt(float x)
{
    float xhalf = 0.5f*x;
    int i = *(int*)&x; // get bits for floating VALUE
    i = 0x5f375a86- (i>>1); // gives initial guess y0
    x = *(float*)&i; // convert bits BACK to float
    x = x*(1.5f-xhalf*x*x); // Newton step, repeating increases accuracy
    return x;
}
// 缩放点积注意力
void scaled_dot_product_attention(float** queries, sequenceSize querySize, float** keys, sequenceSize keySize,
                                  float** values, sequenceSize valueSize, float** output, int d, int* mask) {
    // 1. 计算点积 scores = queries * keys^T / sqrt(d)

    //sequenceSize keys_TSize = {keySize.cols, keySize.rows};
    sequenceSize scoresSize = {querySize.rows, keySize.rows};
    float** scores = (float**)malloc(scoresSize.rows * sizeof(float*));
    for (int i = 0; i < scoresSize.rows; ++i) {
        scores[i] = (float*)malloc(scoresSize.cols * sizeof(float));
        for (int j = 0; j < scoresSize.cols; ++j) {
            scores[i][j] = 0.0; // 初始化
        }
    }
    Linear( queries,  querySize,  scores,  scoresSize,  keys);//key已经是转置后的运算
    //matmul(queries, querySize, keys_T, keys_TSize, scores);//应该使用转置后的K维度，之前用成K的维度了

    for (int i = 0; i < scoresSize.rows; ++i) {
        for (int j = 0; j < scoresSize.cols; ++j) {
            //printf("scores[%d][%d]=%f\n",i,j,scores[i][j]);
            //scores[i][j] /= sqrt(d);
            scores[i][j]*=InvSqrt(d);// 1/sqrt

        }
    }
    //printf("scores\r\n");
    //printppp(scores,scoresSize);
    //替换为Relu激活
    Relu(scores,scoresSize);
    //    printf("Scores Matrix:\n");
//    for (int i = 0; i < querySize.rows; ++i) {
//        for (int j = 0; j < keySize.rows; ++j) {
//            printf("%f ", scores[i][j]);
//        }
//        printf("\n");
//    }
    // 2. 应用带掩码的 Softmax 到 scores
//    float** attention_weights = (float**)malloc(scoresSize.rows * sizeof(float*));
//    for (int i = 0; i < scoresSize.rows; ++i) {
//        attention_weights[i] = (float*)malloc(scoresSize.cols * sizeof(float));
//
//        masked_softmax(scores[i], scoresSize.cols, attention_weights[i], mask);
//    }
//    printf("attention_weights_out:");
//    printppp(attention_weights,scoresSize);
    //score(3,3)
//    printf("attention_weights Matrix:\n");
//    for (int i = 0; i < querySize.rows; ++i) {
//        for (int j = 0; j < keySize.rows; ++j) {
//            printf("%f ", attention_weights[i][j]);
//        }
//        printf("\n");
//    }
		//printf("values_T_malloc\r\n");
    float** values_T= (float**)malloc(valueSize.cols * sizeof(float*));//转置value 为后面计算attention_weights * values准备
    for (int i = 0; i < valueSize.cols; ++i) {
        values_T[i] = (float*)malloc(valueSize.rows * sizeof(float));}
//        for (int j = 0; j < valueSize.rows; ++j) {
//            values_T[i][j] = 0.0; // 初始化
//        }
//    }
    transpose(values, valueSize, values_T);
//    printf("values_T Matrix:\n");
//    for (int i = 0; i < valueSize.cols; ++i) {
//        for (int j = 0; j < valueSize.rows; ++j) {
//            printf("%f ", values_T[i][j]);
//        }
//        printf("\n");
//    }
    // 3. 计算加权求和值 output = attention_weights * values
    Linear( scores,  scoresSize,  output,  valueSize,  values_T);
//    printf("scaled_dot_product_out:");
//    printppp(output,valueSize);
    //matmul(attention_weights, scoresSize, values, valueSize, output);
//    for (int i = 0; i < 3; ++i) {
//        for (int j = 0; j < 4; ++j) {
//            printf("%f ", output[i][j]);
//        }
//        printf("\n");
//    }
    // 释放内存
		//printf("values_T-score__free\r\n");
    for (int i = 0; i < valueSize.cols; ++i) free(values_T[i]);
    free(values_T);

    for (int i = 0; i < scoresSize.rows; ++i) free(scores[i]);
    free(scores);

//    for (int i = 0; i < scoresSize.rows; ++i) free(attention_weights[i]);
//    free(attention_weights);
}

// 矩阵拆分函数  num_splits 头
void split_matrix(float** matrix, sequenceSize matSize, int num_splits, float*** splits) {
    int split_size = matSize.cols / num_splits;//每个头的列数：是输入矩阵的列数除以头的数量
		//printf("split_matrix__malloc\r\n");
    for (int i = 0; i < num_splits; i++) {
        splits[i] = (float **) malloc(matSize.rows * sizeof(float *));
        for (int j = 0; j < matSize.rows; j++) {
            splits[i][j] = (float *) malloc(split_size * sizeof(float));
            for (int k = 0; k < split_size; k++) {
                splits[i][j][k] = matrix[j][i * split_size + k];//输入矩阵从当前行开始，以列开始划分每个头.
                //printf("splits[%d][%d][%d]=%f\n",i,j,k,matrix[j][i * split_size + k]);
            }
        }
    }
//    for (int i = 0; i < num_splits; ++i) {
//        for (int j = 0; j < matSize.rows; ++j) {
//            for (int k = 0; k < split_size; k++) {
//                printf("%f ", splits[i][j][k]);
//            }
//            printf("\n");
//        }
//    }
}
// 矩阵拼接函数
void concat_matrix(float*** splits, sequenceSize splitSize, int num_splits, float** output) {
    int split_size = splitSize.cols;
    for (int i = 0; i < splitSize.rows; i++) {
        for (int j = 0; j < num_splits; j++) {
            for (int k = 0; k < split_size; k++) {
                output[i][j * split_size + k] = splits[j][i][k];

            }
        }
    }
}
// 多头注意力机制
void multi_head_attention(float** Q, sequenceSize QSize, float** K, sequenceSize KSize,
                          float** V, sequenceSize VSize, float** output, int num_heads, int d, int* mask,
                          float** W_o) {
    int head_dim = QSize.cols / num_heads;//4/2=2  32//4=8
		printf("multi_head_attention_begin\r\n");
    float*** Q_heads = (float***)malloc(num_heads * sizeof(float**));
    float*** K_heads = (float***)malloc(num_heads * sizeof(float**));
    float*** V_heads = (float***)malloc(num_heads * sizeof(float**));
    float*** head_outputs = (float***)malloc(num_heads * sizeof(float**));
//float*** Q_heads：指向 float** 类型的指针数组。在多头注意力中，每个头都有自己的 float** 类型的数据结构，因此需要使用三级指针来管理多个头的数据。
    split_matrix(Q, QSize, num_heads, Q_heads);
    split_matrix(K, KSize, num_heads, K_heads);
    split_matrix(V, VSize, num_heads, V_heads);

    for (int i = 0; i < num_heads; i++) {
				printf("head %d\r\n",i);
        head_outputs[i] = (float**)malloc(QSize.rows * sizeof(float*));
        for (int j = 0; j < QSize.rows; j++) {
            head_outputs[i][j] = (float*)malloc(head_dim * sizeof(float));
//            for (int k = 0; k < head_dim; k++) {
//                head_outputs[i][j][k] = 0.0; // 初始化
//            }
        }//Q_heads[i] 是一个二级指针，指向第 i 个头的数据结构
        scaled_dot_product_attention(Q_heads[i], (sequenceSize){QSize.rows, head_dim}, K_heads[i], (sequenceSize){KSize.rows, head_dim},
                                     V_heads[i], (sequenceSize){VSize.rows, head_dim}, head_outputs[i], head_dim, mask);
    }
		//printf("concatenated_output_malloc\r\n");
    float** concatenated_output = (float**)malloc(QSize.rows * sizeof(float*));
    for (int i = 0; i < QSize.rows; ++i) {
        concatenated_output[i] = (float*)malloc(QSize.cols * sizeof(float));
    }
    concat_matrix(head_outputs, (sequenceSize){QSize.rows, head_dim}, num_heads, concatenated_output);
//    printf("concatenated_output:\n");
//    for (int i = 0; i < QSize.rows; ++i) {
//        for (int j = 0; j < QSize.cols; ++j) {
//            printf("%f ", concatenated_output[i][j]);
//        }
//        printf("\n");
//    }

    Linear( concatenated_output,  QSize,  output,  QSize,  W_o);
    //matmul(concatenated_output, QSize, W_o, (sequenceSize){QSize.cols, QSize.cols}, final_output);
    //printf("final_output:\n");
//    for (int i = 0; i < QSize.rows; ++i) {
//        for (int j = 0; j < QSize.cols; ++j) {
//            printf("%f ", final_output[i][j]);
//        }
//        printf("\n");
//    }
//    for (int i = 0; i < QSize.rows; ++i) {
//        for (int j = 0; j < QSize.cols; ++j) {
//            output[i][j] = final_output[i][j];
//        }
//    }
    //printf("Output from multi-head attention (C version):\r\n");
//    printppp(output,QSize);
		//printf("multi_headQKV_concatenated_output_free\r\n");
    for (int i = 0; i < num_heads; i++) {
        for (int j = 0; j < QSize.rows; j++) free(Q_heads[i][j]);
        free(Q_heads[i]);
        for (int j = 0; j < KSize.rows; j++) free(K_heads[i][j]);
        free(K_heads[i]);
        for (int j = 0; j < VSize.rows; j++) free(V_heads[i][j]);
        free(V_heads[i]);
        for (int j = 0; j < QSize.rows; j++) free(head_outputs[i][j]);
        free(head_outputs[i]);
    }
    free(Q_heads);
    free(K_heads);
    free(V_heads);
    free(head_outputs);
    for (int i = 0; i < QSize.rows; ++i) {
        free(concatenated_output[i]);
    }
    free(concatenated_output);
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
void Linear(float** inputmat, sequenceSize inputSize, float** outputmat, sequenceSize outputSize, float** weight) {
    //printf("Linear Begin\r\n");
    for (int i = 0; i < inputSize.rows; i++) {
        for (int j = 0; j < outputSize.cols; j++) {
            outputmat[i][j] = vectorMultiplication(inputmat[i], weight[j], inputSize.cols);
        }
    }
    //printf("Linear Over\r\n");
}
