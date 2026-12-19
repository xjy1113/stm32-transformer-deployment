//
// Created by 林益帆 on 2024/6/30.
//

#include "malloc_free.h"

/*
 * 二重指针空间开辟，不赋值(运算完后有值)
 * */

void mallocForppptr(float** sequenceSpace,sequenceSize spaceSize) //imageSpace三维数组名
{//参数 float** sequenceSpace 表示一个指向 float* 类型的指针，也就是一个二级指针。这意味着 sequenceSpace 本身是一个指针数组，每个元素都是一个指向 float 的指针。
    // for (int k = 0; k < spaceSize.dimsc; k++)
    // {
    //     imageSpace[k] = (float**)malloc(spaceSize.rowsc * sizeof(float*)); // 开辟通道数的空间=行数*行的指针大小
    //     while(imageSpace[k] == NULL){
    //         printf("imageSpace[i] malloc failed\n");
    //         imageSpace[k] = (float**)malloc(spaceSize.rowsc * sizeof(float*));
    //     }
    // }
    for(int i = 0; i < spaceSize.rows; i++){
        sequenceSpace[i] = (float*)malloc(spaceSize.cols * sizeof(float)); // 开辟行数的空间=列数*列中元素的大小(之前用成row了)
				//printf("Address of sequencePtr1[%d]: %p\r\n", i, (void*)sequenceSpace[i]);
        while(sequenceSpace[i] == NULL){
            //printf("imageSpace[j] malloc failed\n");
            printf("spaceSize[%d] malloc failed\n",i);
            sequenceSpace[i] = (float*)malloc(spaceSize.cols * sizeof(float));
            // 可以考虑退出程序或者采取其他措施
            //exit(EXIT_FAILURE);
        }
    }
}
/*
 * 二重指针空间释放
 * */

void freeForppptr(float** sequenceSpace,sequenceSize spaceSize)
{
    // Optimized your memory allocation code
    for (int i = 0; i < spaceSize.rows; i++)
    {
        free((void*)sequenceSpace[i]);
        sequenceSpace[i] = NULL; // 将指针设置为 NULL
    }
    free(sequenceSpace);
    sequenceSpace = NULL; // 将指针设置为 NULL
}

/*
 * sequence输入数据空间开辟,并赋值
 * */
void mallocsequence(float** sequencePtr, sequenceSize inputsequenceSize, float sequence[inputsequenceSize.rows][inputsequenceSize.cols]){
    mallocForppptr(sequencePtr,inputsequenceSize);
    for(int i=0;i<inputsequenceSize.rows;i++){
        for(int j = 0;j<inputsequenceSize.cols;j++){
            sequencePtr[i][j]= sequence[i][j];
            // printf("%f,",sequencePtr[i][j]);
        }
    }
}

/*
 * sequencekernel核空间开辟,并赋值
 * */
void mallocsequenceKernel(float** kernel,sequenceSize kernelsize,float convweight[kernelsize.rows][kernelsize.cols]){
    for (int i = 0; i < kernelsize.rows; i++) {
        kernel[i] = (float*)malloc(kernelsize.cols*sizeof(float)); //两种方式开辟空间
        for (int j = 0; j < kernelsize.cols; j++) {
            kernel[i][j] = convweight[i][j];
            // printf("%f,",kernel[i][j]);
        }
    }
}

/*
 * sequencekernel核空间开辟,并赋值矩阵转置，转置后的值给到开辟的栈内存，在赋值给本身
 * */
void mallocsequenceKernel_Transpose(float ** kernel, sequenceSize kernelsize, float convweight[kernelsize.cols][kernelsize.rows]){
    for (int i = 0; i < kernelsize.rows; i++) {
        kernel[i] = (float*)malloc(kernelsize.cols*sizeof(float));
        for (int j = 0; j < kernelsize.cols; j++) {
            kernel[i][j] = convweight[j][i];
//            printf("%f,",kernel[i][j]);
        }
//        printf("\n");
    }
}

//void freekernel(float**** imageSpace,imageSize spaceSize){
//    for (int n = 0; n < spaceSize.numsc; n++) {
//        freeForppptr(imageSpace[n],spaceSize);
//    }
//    free(imageSpace);
//}



void printppp(float** out, sequenceSize outsize){
    for (int i = 0; i < outsize.rows; ++i) {
        printf("\n");
        for (int j = 0; j < outsize.cols; ++j) {
            printf("%f,",out[i][j]);
        }
    }printf("\n");
}
/*
void printpp(float ** out,imageSize outsize){
    for (int i = 0; i < outsize.rowsc; ++i) {
        printf("\n");
        for (int j = 0; j < outsize.colsc; ++j) {
            printf(" %f,",out[i][j]);
        }
    }
}

*/

