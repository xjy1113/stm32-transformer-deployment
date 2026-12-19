//
// Created by lin-yi fan on 2024/7/5.
//

#ifndef RNN_TEST_PARAM_H
#define RNN_TEST_PARAM_H

//��������
//#define input20_1
#define input128_32
//#define input3_4

#ifdef input20_1
    //main
    #define TimeSteps 20
    #define Features 1

    //cnnnet
    #define simplernn1_filter 32       //��һ��simplernn���˲�������
    #define dense1_filter 16            //��һ��dense���˲�������
    #define output_filter 4             //���������˲�������
#endif //input20_1

#ifdef input128_32
//main
    #define TimeSteps 128
    #define Features 32
    #define key_size 32
    #define query_size 32
    #define value_size 32
    #define Wo_size 32
    #define ffn_dense1_row 32
    #define ffn_dense1_col 64
    #define ffn_dense2_row 64
    #define ffn_dense2_col 32
    #define norm_size 32
    #define dense_row 32
    #define dense_col 4

#endif //input1_20

#ifdef input3_4
//main

#define TimeSteps 3
#define Features 4
#define key_size 4
#define query_size 4
#define value_size 4
#define Wo_size 4
#define ffn_dense1_row 4
#define ffn_dense1_col 5
#define ffn_dense2_row 5
#define ffn_dense2_col 4
#define norm_size 4
#endif //input512_2


#endif //RNN_TEST_PARAM_H
