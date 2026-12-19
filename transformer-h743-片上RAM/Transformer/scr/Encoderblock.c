//
// Created by 陈俊舟 on 2023/8/10.
//


#include "Encoderblock.h"
#include "param.h"
 //示例的权重和偏置项数据（需要根据实际情况进行替换或扩展）
extern float encoder_self_attention_weight_wo[Wo_size][Wo_size]; // 自注意力权重
extern float encoder_feedforward_weight1[ffn_dense1_col][ffn_dense1_row]; // 示例的前馈神经网络第一层权重(5,4)
extern float encoder_feedforward_bias1[ffn_dense1_col]; // 示例的前馈神经网络第一层偏置项
extern float encoder_feedforward_weight2[ffn_dense2_col][ffn_dense2_row]; // 示例的前馈神经网络第二层权重
extern float encoder_feedforward_bias2[ffn_dense2_col]; // 示例的前馈神经网络第二层偏置项
extern float encoder_norm_gamma_1[norm_size]; // 示例的归一化层 gamma 参数
extern float encoder_norm_beta_1[norm_size]; // 示例的归一化层 beta 参数
extern float encoder_norm_gamma_2[norm_size]; // 示例的归一化层 gamma 参数
extern float encoder_norm_beta_2[norm_size]; // 示例的归一化层 beta 参数
/*
 * cnnnet
	@params
		input: 输入图像
		inputSize: 图像矩阵size
	@retval
		res: 返回的分类结果
*/

//  Transformer 编码器函数
void transformer_encoder(float** Q, sequenceSize QSize, float** K, sequenceSize KSize, float** V, sequenceSize VSize,
                        float** sequenceSpace, sequenceSize spaceSize,float** outputspace) {//sequenceSpace为原始输入数据
    // 第一层 编码器块-注意力输出空间开辟
		//printf("attention_out_malloc\r\n");
    sequenceSize attn_out_size = {spaceSize.rows, spaceSize.cols}; // 定义注意力输出的形状变量
    float** attn_out = (float**) malloc(attn_out_size.rows * sizeof(float*));
    mallocForppptr(attn_out, attn_out_size);

    // 第一层 注意力机制 weight_wo矩阵权重空间开辟及赋值
		//printf("weight_wo_malloc\r\n");
    sequenceSize encoder_self_attention_weightsize_wo = {Wo_size,Wo_size};
    float** weight_wo = (float**) malloc(encoder_self_attention_weightsize_wo.rows * sizeof(float*));
    mallocsequenceKernel(weight_wo,encoder_self_attention_weightsize_wo,encoder_self_attention_weight_wo);
    multi_head_attention(Q, QSize, K, KSize, V, VSize, attn_out, 4, 32, NULL, weight_wo);

    //释放weight_wo矩阵权重空间
    freeForppptr(weight_wo,encoder_self_attention_weightsize_wo);
		//printf("weight_wo_free\r\n");
    // Add & Norm 操作 开辟addnorm1输出空间
		printf("Addnorm1\r\n");
    sequenceSize Addnormsize1 = {spaceSize.rows,spaceSize.cols};//(1,32)
    float** addnorm_out1 = (float**)malloc(Addnormsize1.rows*sizeof(float*));
    mallocForppptr(addnorm_out1, Addnormsize1);
    //开辟Addnorm权重空间和偏置空间
		//printf("Addnorm1_weight_bias_malloc\r\n");
    float* addnorm1_weight = (float*)malloc(Addnormsize1.cols*sizeof(float));
    for(int i=0;i<Addnormsize1.cols;i++){
        addnorm1_weight[i] = encoder_norm_gamma_1[i];
    }
    float* addnorm1_bias = (float*)malloc(Addnormsize1.cols*sizeof(float));
    for(int i=0;i<Addnormsize1.cols;i++){
        addnorm1_bias[i] = encoder_norm_beta_1[i];
    }
    addnorm(attn_out, attn_out_size, sequenceSpace, addnorm_out1, addnorm1_weight, addnorm1_bias, 1e-6);
		//printf("Addnorm1_weight_bias-attention_out_free\r\n");
    // 释放注意力输出空间及Addnork权重空间及偏置空间
    freeForppptr(attn_out,attn_out_size);
    free(addnorm1_weight);
    free(addnorm1_bias);

    // 第二层 编码器块-PositionWiseFFN输出空间开辟
		//printf("FFN-output_malloc\r\n");
    sequenceSize ffn_out_size = {spaceSize.rows, spaceSize.cols}; // 定义前馈神经网络输出的形状变量
    float** ffn_out = (float**) malloc(ffn_out_size.rows * sizeof(float*));
    mallocForppptr(ffn_out, ffn_out_size);

    // 第二层 前馈神经网络-第一层全连接权重空间开辟并赋值
		//printf("FFN_linear1_weight_malloc\r\n");
    sequenceSize encoder_feedforward_weight1_size = {ffn_dense1_col,ffn_dense1_row};
    float** feedforward_weight1 = (float**) malloc(encoder_feedforward_weight1_size.rows* sizeof(float*));
    mallocsequenceKernel(feedforward_weight1,encoder_feedforward_weight1_size,encoder_feedforward_weight1);
    //第一层全连接偏置空间开辟
    float* encoder_feedforward_bias_1 = (float*)malloc(encoder_feedforward_weight1_size.rows*sizeof(float));
    for(int i=0;i<encoder_feedforward_weight1_size.rows;i++){
        encoder_feedforward_bias_1[i] = encoder_feedforward_bias1[i];
    }
    //第二层全连接权重空间开辟并赋值
		//printf("FFN_linear2_weight__malloc\r\n");
    sequenceSize encoder_feedforward_weight2_size = {ffn_dense2_col,ffn_dense2_row};
    float** feedforward_weight2 = (float**) malloc(encoder_feedforward_weight2_size.rows* sizeof(float*));
    mallocsequenceKernel(feedforward_weight2,encoder_feedforward_weight2_size,encoder_feedforward_weight2);
    //第2层全连接偏置空间开辟
    float* encoder_feedforward_bias_2 = (float*)malloc(encoder_feedforward_weight2_size.rows*sizeof(float));
    for(int i=0;i<encoder_feedforward_weight2_size.rows;i++){
        encoder_feedforward_bias_2[i] = encoder_feedforward_bias2[i];
    }
		printf("PositionWiseFFN\r\n");
    PositionWiseFFN(addnorm_out1, Addnormsize1, ffn_out, ffn_out_size, feedforward_weight1, encoder_feedforward_bias_1,
                    feedforward_weight2, encoder_feedforward_bias_2, encoder_feedforward_weight1_size);

    //前馈神经网络-第一/二层全连接权重空间释放
		//printf("FFN_linear1-2_weight_free\r\n");
    freeForppptr(feedforward_weight1,encoder_feedforward_weight1_size);
    free(encoder_feedforward_bias_1);
    freeForppptr(feedforward_weight2,encoder_feedforward_weight2_size);
    free(encoder_feedforward_bias_2);
    //printf("PositionWiseFFN_output:\r\n");
//    for (int i = 0; i < ffn_out_size.rows; i++) {
//        for (int j = 0; j < ffn_out_size.cols; j++) {
//            printf("%.4f\t", ffn_out[i][j]);
//        }
//        printf("\n");
//    }
    //Addnorm2输出空间开辟
    sequenceSize AddnormSize2 = {spaceSize.rows, spaceSize.cols};
//    float** addnorm_out2 = (float**)malloc(AddnormSize2.rows *sizeof(float*));
//    mallocForppptr(addnorm_out2,AddnormSize2);
    //Addnorm权重和偏置空间开辟
		//printf("addnorm2_weight_bias_malloc\r\n");
    float* addnorm2_weight = (float*)malloc( AddnormSize2.cols*sizeof(float));
    for(int i=0;i< AddnormSize2.cols;i++){
        addnorm2_weight[i] = encoder_norm_gamma_2[i];
    }
    float* addnorm2_bias = (float*)malloc(Addnormsize1.cols*sizeof(float));
    for(int i=0;i<Addnormsize1.cols;i++){
        addnorm2_bias[i] = encoder_norm_beta_2[i];
    }
    // Add & Norm 操作
		printf("Addnorm2\r\n");
    addnorm(ffn_out, ffn_out_size, addnorm_out1, outputspace, addnorm2_weight, addnorm2_bias, 1e-6);

    // 释放前馈神经网络输出空间
		//printf("FFN-Addnorm1-Addnorm2_weight_free\r\n");
    freeForppptr(ffn_out,ffn_out_size);
    freeForppptr(addnorm_out1,Addnormsize1);
    free(addnorm2_weight);
    free(addnorm2_bias);
    printf("Encoder_end\r\n");
    //printppp(outputspace,ffn_out_size);
//    for (int i = 0; i < AddnormSize2.rows; ++i) {
//        for (int j = 0; j < AddnormSize2.cols; ++j) {
//            printf("%f ", outputspace[i][j]);
//        }
//        printf("\n");
//    }
   //freeForppptr(addnorm_out2,AddnormSize2);

}

