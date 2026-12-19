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
#include "position_encoding.h"
//#include "addnorm.h"
#include "malloc_free.h"
#include "param.h"
//#include "transformer.h"
#include "Encoderblock.h"
#include "spi.h"
//#include<string.h>
//#include"transformerparams.h"
//extern float encoder_self_attention_weight_wq[query_size][query_size];
//extern float encoder_self_attention_weight_wk[key_size][key_size];
//extern float encoder_self_attention_weight_wv[value_size][value_size];
//extern float dense_weight[dense_col][dense_row];
//extern float dense1_bias[dense_col];
#if 0//W25Q128内存分布
uint32_t Input_FlashAddr = 0x800000;
// 定义 Q、K、V 权重在 Flash 中的起始地址
uint32_t Wq_FlashAddr = 0x804000;
uint32_t Wk_FlashAddr = 0x805000;
uint32_t Wv_FlashAddr = 0x806000;
uint32_t Wo_FlashAddr = 0x807000;
uint32_t feedforwardWeight1FlashAddr =0x808000;
uint32_t feedforwardBias1FlashAddr =0x80A000;
uint32_t feedforwardWeight2FlashAddr = 0x80A100;
uint32_t feedforwardBias2FlashAddr =0x80C100;
uint32_t dense_weightFlashAddr=0x80C380;
uint32_t dense1_biasFlashAddr=0x80C580;
// 定义 Q、K、V 结果存储在 Flash 中的起始偏移量
uint32_t Q_FlashOffset = 0x0000;  // （128，32）4个扇区
uint32_t K_FlashOffset = 0x4000;//4个扇区
uint32_t V_FlashOffset = 0x8000;//4个
uint32_t concatenated_outputFlashOffset=0xC000;//4个
uint32_t multiheadoutput_FlashOffset = 0x10000;//4个
uint32_t addnormOutputFlashOffset = 0x14000;//4个
uint32_t ffnOutputFlashOffset=0x18000;//4个
uint32_t encoder_outputFlashOffset = 0x1C000;//4个
uint32_t output_averager_timeFlashOffset =0x20000;//128字节
uint32_t output_FlashOffset =0x20080;//32字节
#endif
uint32_t Input_FlashAddr1 = 0x400000;//4ASK
uint32_t Input_FlashAddr2 = 0x400400;//8PSK
uint32_t Input_FlashAddr3 = 0x400800;//16QAM
// 定义 Q、K、V 权重在 Flash 中的起始地址
uint32_t Wq_FlashAddr = 0x404000;
uint32_t Wk_FlashAddr = 0x405000;
uint32_t Wv_FlashAddr = 0x406000;
uint32_t Wo_FlashAddr = 0x407000;
uint32_t feedforwardWeight1FlashAddr =0x408000;
uint32_t feedforwardBias1FlashAddr =0x40A000;
uint32_t feedforwardWeight2FlashAddr = 0x40A100;
uint32_t feedforwardBias2FlashAddr =0x40C100;
uint32_t dense_weightFlashAddr=0x40C380;
uint32_t dense1_biasFlashAddr=0x40C580;
uint32_t input_projection_weightFlashAddr=0x40C590;//32,2
uint32_t input_projection_biasFlashAddr=0x40C690;//32

// 定义 Q、K、V 结果存储在 Flash 中的起始偏移量
uint32_t Q_FlashOffset = 0x0000;  // （128，32）4个扇区
uint32_t K_FlashOffset = 0x4000;//4个扇区
uint32_t V_FlashOffset = 0x8000;//4个
uint32_t concatenated_outputFlashOffset=0xC000;//4个
uint32_t multiheadoutput_FlashOffset = 0x10000;//4个
uint32_t addnormOutputFlashOffset = 0x14000;//4个
uint32_t ffnOutputFlashOffset=0x18000;//4个
uint32_t encoder_outputFlashOffset = 0x1C000;//4个
uint32_t output_averager_timeFlashOffset =0x20000;//128字节
uint32_t output_FlashOffset =0x20080;//32字节
uint32_t projectOutput_With_PE_FlashAddr=0x200A0;//16384字节
uint32_t Inputproject_out_FlashAddr = 0x280A0;//128，32
int transformer_net(void){
			
			sequenceSize IQinputSize1 = {TimeSteps,2}; // 定义结构体变量：输入序列大小 (128,2)
			sequenceSize inputprojection_out_size = {TimeSteps, 32}; // 定义前馈神经网络输出的形状变量
		
			Linear_from_flash(Input_FlashAddr3,IQinputSize1,Inputproject_out_FlashAddr,
              inputprojection_out_size,input_projection_weightFlashAddr,input_projection_biasFlashAddr);
	    printf("positional_encoding\n\r");
// 初始化位置编码到Flash
		if(init_positional_encoding_flash(TimeSteps, 32) != 0){
				printf("PE init failed\n");
				return -1;
		}

//应用位置编码
		apply_positional_encoding_flash(Inputproject_out_FlashAddr, 
                               projectOutput_With_PE_FlashAddr,
                               inputprojection_out_size);
		
	
		sequenceSize inputsequenceSize1 = {TimeSteps,Features}; // 定义结构体变量：输入序列大小 (128,32)
	
 float* rowBuffer = (float*)malloc(inputsequenceSize1.cols * sizeof(float)); // 临时行缓冲区
				if (!rowBuffer) {
						printf("Memory allocation failed for rowBuffer\n");
						return 5;
				}

				float* outputRow = (float*)malloc(inputsequenceSize1.cols * sizeof(float)); // 输出行缓冲区
				if (!outputRow) {
						printf("Memory allocation failed for outputRow\n");
						free(rowBuffer);
						return 5;
				}
printf("QKV_write_Flash_begin\n\r"); 
// 逐行处理数据
 for (int i = 0; i < inputsequenceSize1.rows; i++) {
									// 从 Flash 中读取第 i 行输入数据
           BSP_W25Qx_Read((uint8_t*)rowBuffer, projectOutput_With_PE_FlashAddr + i * inputsequenceSize1.cols * sizeof(float), inputsequenceSize1.cols * sizeof(float));
									
									// 计算 Q 矩阵的第 i 行并写入 Flash
					LinearSingleRow(rowBuffer, inputsequenceSize1.cols, outputRow, inputsequenceSize1.cols, 
																	Wq_FlashAddr, Q_FlashOffset + i * inputsequenceSize1.cols * sizeof(float));

									// 计算 K 矩阵的第 i 行并写入 Flash
				  LinearSingleRow(rowBuffer, inputsequenceSize1.cols, outputRow, inputsequenceSize1.cols,
																	Wk_FlashAddr, K_FlashOffset + i * inputsequenceSize1.cols * sizeof(float));

									// 计算 V 矩阵的第 i 行并写入 Flash
				LinearSingleRow(rowBuffer, inputsequenceSize1.cols, outputRow, inputsequenceSize1.cols, 
																	Wv_FlashAddr, V_FlashOffset + i * inputsequenceSize1.cols * sizeof(float));}
// 释放临时缓冲区
free(outputRow);
free(rowBuffer);

printf("QKV_write_Flash_end\n\r"); 

		printf("encoder_begin\n\r"); 

		sequenceSize QSize = {inputsequenceSize1.rows, inputsequenceSize1.cols};
    sequenceSize KSize = {inputsequenceSize1.rows, inputsequenceSize1.cols};
    sequenceSize VSize = {inputsequenceSize1.rows, inputsequenceSize1.cols};
    transformer_encoder(Q_FlashOffset, K_FlashOffset, V_FlashOffset,
                    QSize, KSize, VSize,Wo_FlashAddr,concatenated_outputFlashOffset, multiheadoutput_FlashOffset,
										projectOutput_With_PE_FlashAddr,addnormOutputFlashOffset,ffnOutputFlashOffset,feedforwardWeight1FlashAddr,
		                feedforwardBias1FlashAddr,feedforwardWeight2FlashAddr,feedforwardBias2FlashAddr,
										encoder_outputFlashOffset); 
		printf("encoder_end\n\r"); 
    //平均输出空间开辟
		printf("average_over_time__malloc\r\n");
// 分配输出数组，用于存储平均值
		float* average_output = (float*)malloc(QSize.cols * sizeof(float));//128字节
		if (average_output == NULL) {printf("Memory allocation failed for average_output\n");}
			// 计算每列的平均值
		average_over_time(encoder_outputFlashOffset, QSize, average_output,output_averager_timeFlashOffset);
		free(average_output);
		
		float* input_linear = (float*)malloc(QSize.cols * sizeof(float));//128字节
		if (input_linear == NULL) {printf("Memory allocation failed for average_output\n");}
		float* output_linear = (float*)malloc(4 * sizeof(float));//4列  32字节
    float* dense_bias = (float*)malloc( dense_col* sizeof(float));//4列  32字节
		
    BSP_W25Qx_Read((uint8_t*)dense_bias, dense1_biasFlashAddr, dense_col * sizeof(float));
		BSP_W25Qx_Read((uint8_t*)input_linear, output_averager_timeFlashOffset, QSize.cols * sizeof(float));
    LinearFNN_from_flash(input_linear, QSize.cols, output_linear, dense_col, dense_weightFlashAddr, dense_bias);
		printf("Transformer_Linear output:\n ");
		 for (int k = 0; k < dense_col; ++k) {
            printf("%f\n ", output_linear[k]);
        }
		//BSP_W25Qx_Write((uint8_t*)output_linear, output_FlashOffset , dense_col* sizeof(float));
		free(input_linear);
		free(dense_bias);		

    //softmax
    int *resptr = (int*)malloc(sizeof(int)*2);
    matMaxIt(&output_linear,(sequenceSize){1, dense_col},resptr);
		free(output_linear);
    //int i,k,tmp=0;**/
		int k=0;
    printf("\r\n");
    printf("max_x = %d, max_y = %d\r\n",resptr[0],resptr[1]); // 第几张图的分类结果为第几类
    k = resptr[1];
    printf("matmax=%d \r\n",k);
    free(resptr);

    return k;
}

