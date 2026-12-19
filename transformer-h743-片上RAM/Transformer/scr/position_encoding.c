//
// Created by 86151 on 2025/4/16.
//

#include "position_encoding.h"
//
// Created by 86151 on 2025/4/16.
//
#include "malloc_free.h"
#include <math.h>

float** positional_enc = NULL;

// 初始化位置编码（返回0成功，-1失败）
int init_positional_encoding(int max_seq_len, int d_model) {
    // 参数有效性检查
    if(max_seq_len > MAX_SUPPORT_SEQ || d_model > MAX_D_MODEL || d_model%2 != 0){
        return -1;
    }
    // 分配内存
    positional_enc = (float**)malloc(max_seq_len * sizeof(float*));
    if(!positional_enc) return -1;
    for(int pos=0; pos<max_seq_len; pos++){
        positional_enc[pos] = (float*)malloc(d_model * sizeof(float));
        if(!positional_enc[pos]) return -1;
        // 计算位置编码
        for(int i=0; i<d_model/2; i++){
            float denominator = expf(-(2.0f*i)/d_model * logf(10000.0f));
            float angle = pos * denominator;
            positional_enc[pos][2*i]   = sinf(angle);
            positional_enc[pos][2*i+1] = cosf(angle);
        }
    }
    return 0;
}

// 释放位置编码内存
void free_positional_encoding(int max_seq_len) {
    if(positional_enc){
        for(int pos=0; pos<max_seq_len; pos++){
            free(positional_enc[pos]);
        }
        free(positional_enc);
        positional_enc = NULL;
    }
}