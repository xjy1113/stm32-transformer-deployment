//
// Created by 86151 on 2025/4/16.
//
#include "position_encoding.h"
//
// Created by 86151 on 2025/4/16.

#include "malloc_free.h"
#include <math.h>
#define POS_ENC_FLASH_ADDR 0x240A0// 指定位置编码存储的起始地址


// 初始化位置编码（返回0成功，-1失败）
// 初始化位置编码并写入Flash
int init_positional_encoding_flash(int max_seq_len, int d_model) {
    // 参数检查
    if(max_seq_len > MAX_SUPPORT_SEQ || d_model > MAX_D_MODEL || d_model%2 != 0){
        return -1;
    }

    // 临时内存缓冲
    float* pe_row = (float*)malloc(d_model * sizeof(float));
    if(!pe_row) return -1;

    // 逐行计算并写入Flash
    for(int pos=0; pos<max_seq_len; pos++){
        for(int i=0; i<d_model/2; i++){
            float denominator = expf(-(2.0f*i)/d_model * logf(10000.0f));
            float angle = pos * denominator;
            pe_row[2*i]   = sinf(angle);
            pe_row[2*i+1] = cosf(angle);
        }
        
        // 写入Flash（按页对齐写入）
        uint32_t write_addr = POS_ENC_FLASH_ADDR + pos * d_model * sizeof(float);
        BSP_W25Qx_Write((uint8_t*)pe_row, write_addr, d_model * sizeof(float));
    }

    free(pe_row);
    return 0;
}


void apply_positional_encoding_flash(uint32_t input_flash_addr, uint32_t output_flash_addr, 
                                   sequenceSize size) {
    // 临时缓冲
    float* input_row = (float*)malloc(size.cols * sizeof(float));
    float* pe_row = (float*)malloc(size.cols * sizeof(float));
    
    for(int pos=0; pos<size.rows; pos++){//128行
        // 从Flash读取输入数据
        uint32_t input_addr = input_flash_addr + pos * size.cols * sizeof(float);
        BSP_W25Qx_Read((uint8_t*)input_row, input_addr, size.cols * sizeof(float));
         // 打印原始输入数据
//        printf("Input before PE:\n");
//        for(int dim=0; dim<size.cols; dim++){
//            printf("%.4f ", input_row[dim]);
//            if((dim+1) % 8 == 0) printf("\n\r"); // 每8个元素换行
//        }
        printf("\n");
        // 从Flash读取位置编码
        uint32_t pe_addr = POS_ENC_FLASH_ADDR + pos * size.cols * sizeof(float);
        BSP_W25Qx_Read((uint8_t*)pe_row, pe_addr, size.cols * sizeof(float));
        // 打印位置编码
//        printf("Positional Encoding:\n\r");
//        for(int dim=0; dim<size.cols; dim++){
//            printf("%.4f ", pe_row[dim]);
//            if((dim+1) % 8 == 0) printf("\n\r");
//        }
        printf("\n");
        // 应用位置编码
        for(int dim=0; dim<size.cols; dim++){//32列
            input_row[dim] = input_row[dim] * sqrtf(size.cols) + pe_row[dim];
        }
       // 打印处理后的数据
//        printf("Output after PE:\n\r");
//        for(int dim=0; dim<size.cols; dim++){
//            printf("%.4f ", input_row[dim]);
//            if((dim+1) % 8 == 0) printf("\n\r");
//        }
        printf("\n");
        // 写回Flash
        uint32_t output_addr = output_flash_addr + pos * size.cols * sizeof(float);
        BSP_W25Qx_Write((uint8_t*)input_row, output_addr, size.cols * sizeof(float));
				
    }
    
    free(input_row);
    free(pe_row);
}