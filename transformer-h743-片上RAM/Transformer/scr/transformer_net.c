//
// Created by lin-yifan on 2024/7/5.
//
/*模型概括：
----------------------------------------------------------------
        Layer (type)               Output Shape         Param #
================================================================
            Linear-1              [-1, 128, 32]              96
           Dropout-2              [-1, 128, 32]               0
PositionalEncoding-3              [-1, 128, 32]               0
            Linear-4              [-1, 128, 32]           1,024
            Linear-5              [-1, 128, 32]           1,024
            Linear-6              [-1, 128, 32]           1,024
           Dropout-7             [-1, 128, 128]               0
DotProductAttention-8               [-1, 128, 8]               0
            Linear-9              [-1, 128, 32]           1,024
MultiHeadAttention-10              [-1, 128, 32]               0
          Dropout-11              [-1, 128, 32]               0
        LayerNorm-12              [-1, 128, 32]              64
          AddNorm-13              [-1, 128, 32]               0
           Linear-14              [-1, 128, 64]           2,112
             ReLU-15              [-1, 128, 64]               0
           Linear-16              [-1, 128, 32]           2,080
  PositionWiseFFN-17              [-1, 128, 32]               0
          Dropout-18              [-1, 128, 32]               0
        LayerNorm-19              [-1, 128, 32]              64
          AddNorm-20              [-1, 128, 32]               0
     EncoderBlock-21              [-1, 128, 32]               0
TransformerEncoder-22              [-1, 128, 32]               0
           Linear-23                    [-1, 4]             132
ModulationClassificationModel-24                    [-1, 4]               0
================================================================
Total params: 8,644
Trainable params: 8,644
Non-trainable params: 0
----------------------------------------------------------------
Input size (MB): 0.00
Forward/backward pass size (MB): 0.82
Params size (MB): 0.03
Estimated Total Size (MB): 0.85
----------------------------------------------------------------
 */
#include "transformer_net.h"
//#include "addnorm.h"
#include "malloc_free.h"
#include "param.h"
//#include "transformer.h"
#include "Encoderblock.h"
#include "transformerparams.h"
extern float encoder_self_attention_weight_wq[query_size][query_size];
extern float encoder_self_attention_weight_wk[key_size][key_size];
extern float encoder_self_attention_weight_wv[value_size][value_size];
extern float dense_weight[dense_col][dense_row];
extern float dense1_bias[dense_col];
int transformer_net(float** sequencePtr1,sequenceSize inputsequenceSize1){

    //编码器输入
    // 创建Q, K, V的输出矩阵
		printf("QKV_malloc\r\n");
    sequenceSize QSize = {inputsequenceSize1.rows, inputsequenceSize1.cols};
    sequenceSize KSize = {inputsequenceSize1.rows, inputsequenceSize1.cols};
    sequenceSize VSize = {inputsequenceSize1.rows, inputsequenceSize1.cols};
    float** Q_transformed = (float**)malloc(QSize.rows * sizeof(float*));
    float** K_transformed = (float**)malloc(KSize.rows * sizeof(float*));
    float** V_transformed = (float**)malloc(VSize.rows * sizeof(float*));

    mallocForppptr(Q_transformed, QSize);
    mallocForppptr(K_transformed, KSize);
    mallocForppptr(V_transformed, VSize);
    //QKV的权重矩阵开辟并赋值
		//printf("QKV_wieght_malloc\r\n");
    sequenceSize encoder_self_attention_weight_wq_size = {query_size,query_size};//(32,32)
    float** encoder_self_attention_weight_wq_weight = (float**) malloc(encoder_self_attention_weight_wq_size.rows* sizeof(float*));
    mallocsequenceKernel(encoder_self_attention_weight_wq_weight,encoder_self_attention_weight_wq_size,encoder_self_attention_weight_wq);
    //K
    sequenceSize encoder_self_attention_weight_wk_size = {key_size,key_size};//(32,32)
    float** encoder_self_attention_weight_wk_weight = (float**) malloc(encoder_self_attention_weight_wk_size.rows* sizeof(float*));
    mallocsequenceKernel(encoder_self_attention_weight_wk_weight,encoder_self_attention_weight_wk_size,encoder_self_attention_weight_wk);
    //v
    sequenceSize encoder_self_attention_weight_wv_size = {value_size,value_size};//(32,32)
    float** encoder_self_attention_weight_wv_weight = (float**) malloc(encoder_self_attention_weight_wv_size.rows* sizeof(float*));
    mallocsequenceKernel(encoder_self_attention_weight_wv_weight,encoder_self_attention_weight_wv_size,encoder_self_attention_weight_wv);
    // 应用线性变换
    Linear(sequencePtr1,inputsequenceSize1,Q_transformed,QSize, encoder_self_attention_weight_wq_weight);
    Linear(sequencePtr1,inputsequenceSize1,K_transformed,KSize, encoder_self_attention_weight_wk_weight);
    Linear(sequencePtr1,inputsequenceSize1,V_transformed,VSize, encoder_self_attention_weight_wv_weight);
//    printf("V_transformed:\n");
//    printppp(V_transformed,QSize);
    //编码器输出空间开辟
		//printf("encoder_output_malloc\r\n");
    sequenceSize encoder_outsize = {inputsequenceSize1.rows, inputsequenceSize1.cols}; //定义第一层输出的形状变量(与设置的滤波器个数有关)
    float** encoder_out1 = (float**) malloc(encoder_outsize.rows* sizeof(float*));
    mallocForppptr(encoder_out1,encoder_outsize);
		printf("Encoder_begin\r\n");
    transformer_encoder(Q_transformed, QSize, K_transformed, KSize, V_transformed, VSize,
                        sequencePtr1,  inputsequenceSize1,encoder_out1);
    // 释放Q, K, V的输出矩阵空间
		//printf("QKV_free\r\n");
    freeForppptr(Q_transformed,QSize);
    freeForppptr(K_transformed,KSize);
    freeForppptr(V_transformed,VSize);
    //平均输出空间开辟
		//printf("average_over_time__malloc\r\n");
    float** output = (float**)malloc(1 * sizeof(float));
    for (int i = 0; i < 1; i++) {
        output[i] = (float*)malloc(inputsequenceSize1.cols * sizeof(float));}
    average_over_time_1(encoder_out1, encoder_outsize, output);
    // 打印输出结果
    //printf("average_over_time-Output:\r\n");
    //printppp(output,(sequenceSize){1,inputsequenceSize1.cols});
		//printf("\r\n");
		//printf("encoder_out1_free\r\n");
    freeForppptr(encoder_out1,encoder_outsize);
    // 全连接输出空间开辟
		//printf("MLP_output_malloc\r\n");
    sequenceSize linear_outsize = {1,dense_col};//
    float** linear_out = (float**)malloc(linear_outsize.rows*sizeof(float*));
    mallocForppptr(linear_out, linear_outsize);

    //开辟全连接权重矩阵的空间
		//printf("MLP_weight_bias_malloc\r\n");
    sequenceSize denseweightsize = {dense_col,dense_row};//(
    float** denseweight1 = (float**) malloc(denseweightsize.rows* sizeof(float*));
    mallocsequenceKernel(denseweight1,denseweightsize,  dense_weight);

    //开辟全连接偏置项矩阵的空间
    float* densebias1 = (float*)malloc(denseweightsize.rows*sizeof(float));
    for(int i=0;i<denseweightsize.rows;i++){
        densebias1[i] = dense1_bias[i];
    }
    LinearFNN(output, (sequenceSize){1, inputsequenceSize1.cols}, linear_out, linear_outsize, denseweight1,  densebias1);
		//释放全连接权重矩阵-偏置项矩阵的空间
		//printf("MLP_weight_bias_free\r\n");
		freeForppptr(denseweight1, denseweightsize);
    free(densebias1);
		printf("Transformer_Linear_output:\r\n");
    printppp(linear_out,linear_outsize);
    //softmax
    int *resptr = (int*)malloc(sizeof(int)*2);
    matMaxIt(linear_out,linear_outsize,resptr);

    //int i,k,tmp=0;
		int k=0;
    printf("\r\n");
    printf("max_x = %d, max_y = %d\r\n",resptr[0],resptr[1]); // 第几张图的分类结果为第几类
    k = resptr[1];
    printf("matmax=%d \r\n",k);
		//printf("MLP-average_over_time-Output_free\r\n");
    free(resptr);
    freeForppptr(output, (sequenceSize){1, inputsequenceSize1.cols});
    freeForppptr(linear_out, linear_outsize);
    return k;
}

