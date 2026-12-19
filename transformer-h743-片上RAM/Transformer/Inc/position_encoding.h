//
// Created by 86151 on 2025/4/16.
//

#ifndef RNN_MONOLAYER_POSITION_ENCODING_H
#define RNN_MONOLAYER_POSITION_ENCODING_H
#define MAX_SUPPORT_SEQ 512  // 支持的最大序列长度
#define MAX_D_MODEL     512  // 支持的最大嵌入维度
extern float** positional_enc ;
int init_positional_encoding(int max_seq_len, int d_model);
void free_positional_encoding(int max_seq_len) ;
#endif //RNN_MONOLAYER_POSITION_ENCODING_H
