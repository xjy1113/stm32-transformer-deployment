//
// Created by �¿��� on 2023/8/10.
//

#ifndef AI_C_CNNNET_H
#define AI_C_CNNNET_H

#include "malloc_free.h"
//#include "transformerparams.h"
#include "transformer.h"

#include "FFN.h"

//void transformer_encoder(float** Q, sequenceSize QSize, float** K, sequenceSize KSize, float** V, sequenceSize VSize,
//                        float** sequenceSpace, sequenceSize spaceSize);
//void transformer_encoder(float** Q, sequenceSize QSize, float** K, sequenceSize KSize, float** V, sequenceSize VSize,
//                         float** sequenceSpace, sequenceSize spaceSize,float** outputspace);
void transformer_encoder(uint32_t Q_FlashOffset, uint32_t K_FlashOffset, uint32_t V_FlashOffset,
                         sequenceSize QSize, sequenceSize KSize, sequenceSize VSize,
                         uint32_t Wo_FlashAddr,uint32_t concatenated_outputFlashOffset,
												uint32_t outputFlashOffset_multi_head,uint32_t residualFlashOffset,
												uint32_t addnormOutputFlashOffset, uint32_t ffnOutputFlashOffset,  // 新增参数
                         uint32_t feedforwardWeight1FlashAddr, uint32_t feedforwardBias1FlashAddr,
                         uint32_t feedforwardWeight2FlashAddr, uint32_t feedforwardBias2FlashAddr,
													uint32_t encoder_outputFlashOffset) ;


#endif //AI_C_CNNNET_H
