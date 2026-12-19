//
// Created by Linyifan on 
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
extern uint32_t Wo_FlashAddr;
/*
 * cnnnet
	@params
		input: 输入图像
		inputSize: 图像矩阵size
	@retval
		res: 返回的分类结果
*/

//  Transformer 编码器函数
void transformer_encoder(uint32_t Q_FlashOffset, uint32_t K_FlashOffset, uint32_t V_FlashOffset,
                         sequenceSize QSize, sequenceSize KSize, sequenceSize VSize,
                         uint32_t Wo_FlashAddr,uint32_t concatenated_outputFlashOffset,
													uint32_t outputFlashOffset_multi_head,uint32_t residualFlashOffset,
												uint32_t addnormOutputFlashOffset, uint32_t ffnOutputFlashOffset,  // 新增参数
                         uint32_t feedforwardWeight1FlashAddr, uint32_t feedforwardBias1FlashAddr,
                         uint32_t feedforwardWeight2FlashAddr, uint32_t feedforwardBias2FlashAddr,
												uint32_t encoder_outputFlashOffset) {//sequenceSpace为原始输入数据

//    sequenceSize attn_out_size = {spaceSize.rows, spaceSize.cols};
// 调用优化后的多头注意力函数
    printf("multi_head_attention_begin\n\r"); 
    multi_head_attention(Q_FlashOffset, K_FlashOffset, V_FlashOffset,
                         QSize, KSize, VSize, concatenated_outputFlashOffset,
													outputFlashOffset_multi_head,4, 32, NULL, Wo_FlashAddr);

    // Add & Norm 操作 开辟addnorm1输出空间
		//printf("Addnorm1_weight_bias_malloc\n");
	// 从 Flash 中读取 Addnorm 权重和偏置
    float* addnorm1_weight = (float*)malloc(QSize.cols * sizeof(float));
    BSP_W25Qx_Read((uint8_t*)addnorm1_weight, 0x40C180, QSize.cols * sizeof(float));
    
    float* addnorm1_bias = (float*)malloc(QSize.cols * sizeof(float));
    BSP_W25Qx_Read((uint8_t*)addnorm1_bias, 0x40C200, QSize.cols * sizeof(float));
		printf("Addnorm1\r\n");
   // 调用 Add & Norm 函数（注意：需要从 Flash 中读取 attn_out）
    addnorm_from_flash(outputFlashOffset_multi_head, QSize, residualFlashOffset, addnorm1_weight, addnorm1_bias, 1e-6,addnormOutputFlashOffset);
		//printf("Addnorm1_weight_bias-attention_out_free\r\n");
		  // 释放内存
    free(addnorm1_weight);
    free(addnorm1_bias);

//    // 第二层 编码器块-PositionWiseFFN输出空间开辟

    // 调用 FFN 函数
		printf("PositionWiseFFN\r\n");
    PositionWiseFFN_from_flash(addnormOutputFlashOffset, QSize, ffnOutputFlashOffset, QSize, 
                               feedforwardWeight1FlashAddr, feedforwardBias1FlashAddr, 
                               feedforwardWeight2FlashAddr, feedforwardBias2FlashAddr);

		float* addnorm2_weight = (float*)malloc(QSize.cols * sizeof(float));
    BSP_W25Qx_Read((uint8_t*)addnorm2_weight, 0x40C280, QSize.cols * sizeof(float));
    
    float* addnorm2_bias = (float*)malloc(QSize.cols * sizeof(float));
    BSP_W25Qx_Read((uint8_t*)addnorm2_bias, 0x40C300, QSize.cols * sizeof(float));

		printf("Addnorm2\r\n");
		addnorm_from_flash(ffnOutputFlashOffset, QSize, addnormOutputFlashOffset, addnorm2_weight, addnorm2_bias, 1e-6,encoder_outputFlashOffset);
		free(addnorm2_weight);
    free(addnorm2_bias);


}

