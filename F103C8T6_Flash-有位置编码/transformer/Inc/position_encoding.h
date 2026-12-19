//
// Created by 86151 on 2025/4/16.
//

#ifndef RNN_MONOLAYER_POSITION_ENCODING_H
#define RNN_MONOLAYER_POSITION_ENCODING_H
#define MAX_SUPPORT_SEQ 512  // 支持的最大序列长度
#define MAX_D_MODEL     512  // 支持的最大嵌入维度
#include "addnorm.h"
extern float** positional_enc ;
void apply_positional_encoding_flash(uint32_t input_flash_addr, uint32_t output_flash_addr, 
                                   sequenceSize size);
int init_positional_encoding_flash(int max_seq_len, int d_model);
#endif //RNN_MONOLAYER_POSITION_ENCODING_H
