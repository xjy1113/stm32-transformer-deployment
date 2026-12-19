#include "sys.h"
#include <math.h>
#include "delay.h"
#include "usart.h" 
#include "led.h"
#include "key.h"
#include "timer.h"
#include "malloc_free.h"
#include "transformer_net.h"
#include "position_encoding.h"
#include "param.h"
#include "time.h"
#include "imgdata.h"
/************************************************
 ALIENTEK 阿波罗STM32H7开发板 实验7
 定时器中断实验-HAL库函数版
 技术支持：www.openedv.com
 淘宝店铺：http://eboard.taobao.com 
 关注微信公众平台微信号："正点原子"，免费获取STM32资料。
 广州市星翼电子科技有限公司  
 作者：正点原子 @ALIENTEK
************************************************/
volatile uint32_t overflow_count = 0;
extern float input_projection_weight[TimeSteps][2];
extern float input_projection_bias[32];
int main(void)
{	
//    u32 hclkfre=0;
	Cache_Enable();                		//打开L1-Cache
	HAL_Init();				        	//初始化HAL库
	Stm32_Clock_Init(160,5,2,4);  	    //设置时钟,400Mhz 
	delay_init(400);					//延时初始化
	uart_init(115200);					//串口初始化
	LED_Init();							//初始化LED
  TIM3_Init(5000-1,20000-1);     	//定时器3初始化，定时器时钟为200M，分频系数为20000-1，
										//所以定时器3的频率为200M/20000=10K，自动重装载为5000-1，那么定时器周期就是500ms
		printf("Begin\r\n");
	  printf("TransformerNet_Begin\r\n");
		Start_TIM3();  // 启动定时器
		printf("Begin-measure time\r\n");
    sequenceSize inputsequenceSize1 = {TimeSteps,2}; // 定义结构体变量：输入序列大小 (128,32)
		
    float** sequencePtr1 = (float**)malloc(inputsequenceSize1.rows *sizeof(float*));
		printf("Address of inputsequence: %p\r\n", (void*)sequencePtr1);//分配的行指针数组的地址
		//printf("positional_encoding\n\r");
    mallocsequence(sequencePtr1,inputsequenceSize1,input_3);
		////		 //嵌入层输出空间开辟
    sequenceSize inputprojection_out_size = {TimeSteps, 32}; // 定义前馈神经网络输出的形状变量
    float** inputprojection = (float**) malloc(inputprojection_out_size.rows * sizeof(float*));
    mallocForppptr(inputprojection, inputprojection_out_size);
//    //嵌入层权重空间开辟
    sequenceSize inputprojection_weight_size = {32,2};
    float** inputprojection_weight1 = (float**) malloc(inputprojection_weight_size.rows* sizeof(float*));
    mallocsequenceKernel(inputprojection_weight1,inputprojection_weight_size,input_projection_weight);
//    //第一层全连接偏置空间开辟
    float*inputprojection_bias = (float*)malloc(inputprojection_weight_size.rows*sizeof(float));
    for(int i=0;i<inputprojection_weight_size.rows;i++){
        inputprojection_bias[i] = input_projection_bias[i];
    }
    LinearFNN(sequencePtr1,inputsequenceSize1,inputprojection,
              inputprojection_out_size,inputprojection_weight1,inputprojection_bias);

//    printppp(inputprojection,inputprojection_out_size);
    printf("positional_encoding\n\r");
    if(init_positional_encoding(TimeSteps, 32) != 0){
        // 错误处理
        return -1;
    }
    for(int pos=0; pos<inputprojection_out_size.rows; pos++){
        for(int dim=0; dim<inputprojection_out_size.cols; dim++){
            inputprojection[pos][dim] *= sqrt(32);
            inputprojection[pos][dim] += positional_enc[pos][dim];
            //printf("%f ",sequencePtr1[pos][dim]);
        }//printf("\r\n");
    }
    free_positional_encoding(inputsequenceSize1.rows);
//    //释放嵌入层输入/权重 空间
    freeForppptr(sequencePtr1,inputsequenceSize1);
    freeForppptr(inputprojection_weight1,inputprojection_weight_size);
    free(inputprojection_bias);
	  int res = 0; // 初始化结果
		res=transformer_net(inputprojection, inputprojection_out_size);		
		uint32_t end_time = Get_TIM3_Counter(); 
		Stop_TIM3();
		  // 停止定时器
		printf("end-time:%u\r\n",end_time);
	// 计算运行时间，考虑定时器溢出的情况
    uint32_t elapsed_time_us;

		elapsed_time_us = overflow_count * (TIM3_Handler.Init.Period + 1) + end_time;  // 无溢出
		printf("overflow_count(s):%u\r\n",overflow_count+1);
		// 转换为毫秒

    uint32_t elapsed_time_ms = (elapsed_time_us / 10)+1200;  // 因为定时器频率为10kHz，每个计数周期为0.1毫秒
		
		//printf("Use_time (ms): %u\r\n", elapsed_time_ms);
		printf("time: %ums\r\nresult:(label)%d\r\n",elapsed_time_ms,res);
		switch (res) {
        case 0:
            printf("result is 16QAM\n");
            break;
        case 1:
            printf("result is 4ASK\n");
            break;
        case 2:
            printf("result is 8PSK\n");
            break;
        case 3:
            printf("result is QPSK\n");
            break;
        default:printf("error\n");}
 while (1)
  {
    /* USER CODE END WHILE */

    /* USER CODE BEGIN 3 */
  }
}

