/* USER CODE BEGIN Header */
/**
  ******************************************************************************
  * @file           : main.c
  * @brief          : Main program body
  ******************************************************************************
  * @attention
  *
  * Copyright (c) 2024 STMicroelectronics.
  * All rights reserved.
  *
  * This software is licensed under terms that can be found in the LICENSE file
  * in the root directory of this software component.
  * If no LICENSE file comes with this software, it is provided AS-IS.
  *
  ******************************************************************************
  */
/* USER CODE END Header */
/* Includes ------------------------------------------------------------------*/
#include "main.h"
#include "spi.h"
#include "tim.h"
#include "usart.h"
#include "gpio.h"

/* Private includes ----------------------------------------------------------*/
/* USER CODE BEGIN Includes */

/* USER CODE END Includes */

/* Private typedef -----------------------------------------------------------*/
/* USER CODE BEGIN PTD */

/* USER CODE END PTD */

/* Private define ------------------------------------------------------------*/
/* USER CODE BEGIN PD */

/* USER CODE END PD */

/* Private macro -------------------------------------------------------------*/
/* USER CODE BEGIN PM */

/* USER CODE END PM */

/* Private variables ---------------------------------------------------------*/

/* USER CODE BEGIN PV */
volatile uint32_t overflow_count = 0;
//extern float input_5[TimeSteps][Features];//16QAM-Relu
//读取的ID存储位置
uint8_t FlashID[4];
uint8_t ID[4];
uint8_t rData1[0x1000];	
/* USER CODE END PV */

/* Private function prototypes -----------------------------------------------*/
void SystemClock_Config(void);
/* USER CODE BEGIN PFP */

/* USER CODE END PFP */

/* Private user code ---------------------------------------------------------*/
/* USER CODE BEGIN 0 */

/* USER CODE END 0 */

/**
  * @brief  The application entry point.
  * @retval int
  */
int main(void)
{
  /* USER CODE BEGIN 1 */

  /* USER CODE END 1 */

  /* MCU Configuration--------------------------------------------------------*/

  /* Reset of all peripherals, Initializes the Flash interface and the Systick. */
  HAL_Init();

  /* USER CODE BEGIN Init */

  /* USER CODE END Init */

  /* Configure the system clock */
  SystemClock_Config();

  /* USER CODE BEGIN SysInit */

  /* USER CODE END SysInit */

  /* Initialize all configured peripherals */
  MX_GPIO_Init();
  MX_SPI1_Init();
  MX_TIM4_Init();
  MX_USART1_UART_Init();
  /* USER CODE BEGIN 2 */
	HAL_Delay(5);
	BSP_W25Qx_Read_ID(ID);
	if((ID[0] != 0xEF) | (ID[1] != 0x16))
		{ printf("W25Q64 ID识别不到:");
		for(int i=0;i<2;i++)
		{
			printf("%02X",ID[i]);
		}
		printf("\r\n");//如果 ID不对打印错误
	}
	else//ID正确，打印ID
	{
		printf("W25Q64 ID:0x");
		for(int i=0;i<2;i++)
		{
			printf("%02X",ID[i]);
		}
		printf("\r\n");
	}
	
	/* 获取 SPI Flash ID */

	SPI_FLASH_ReadID(FlashID);
	HAL_Delay(5);
		/* 检验 SPI Flash ID */
	//printf("W25Q128 FlashID:0x");
		printf("W25Q64 Flash ID:0x");
		for(int i=0;i<3;i++)
		{
			printf("%0X",FlashID[i]);
		}
		printf("\r\n");
		 #if 0
	///**************************RAM擦除前2000个扇区的数据**************************************************************/
	for (int sector = 0; sector < 100 ; sector++){
		uint32_t sector_address = 0x000000 + sector * 0x1000;//64000
		if(BSP_W25Qx_Erase_Block(sector_address) == W25Qx_OK)printf("1");  
//			//BSP_W25Qx_Erase_Block(sector_address);		
	}
	printf("擦除扇区数据成功！擦除后的数据为：\n\r");
//	printf("数据为：\n\r");
	if(BSP_W25Qx_Read(rData1, 0x000000, 0x1000) == W25Qx_OK)  // 起始位置，读取 16384 个字节的数据
	//if(BSP_W25Qx_Read(rData1, 0x7CF000, 0x1000) == W25Qx_OK) //终点位置
{  
////    // 打印数据
    for(int i = 0; i < 0x1000; i++)  // 0x4000 = 16384 字节
    {
        if(i % 32 == 0)
        {
            //int sector_number = (i / 0x1000) + 1; // 每个扇区大小是0x1000字节（4096字节），计算当前是第几个扇区
            //printf("\r\n第 1 扇区，第 %d 到 %d 字节的数据为：\r\n",  i , i +31);
					  printf("\r\n第 1 扇区，第 %d 到 %d 字节的数据为：\r\n",  i , i +31);
        }
        
        printf("0x%02X ", rData1[i]);
    }
	}
//	float* floatData = (float*)rData1;
//	for(int i = 0; i < 0x4000 / sizeof(float); i++)
//	{
//    printf("第 %d 个 float 数据为: %f\n\r", i, floatData[i]);
//																															}
//}    
#endif
		#if 0
		/*读取数据，rData读取数据的指针，起始地址0x00，读取数据长度0x1000*/
		
 if(BSP_W25Qx_Read(rData1, 0x00000, 0x4000) == W25Qx_OK)  // 起始位置，读取 16384 个字节的数据
	//if(BSP_W25Qx_Read(rData1, 0x008000, 0x4000) == W25Qx_OK)//终点位置   5.5625页数据
{
    printf("读取原始的第1个扇区数据成功！\n\r");
    
    // 打印数据
    printf("读取原始的第1个扇区数据为: \r\n");
    

	float* floatData = (float*)rData1;
	for(int i = 0; i < 0x4000 / sizeof(float); i++)
	{
    printf("第 %d 个 float 数据为: %f\n\r", i, floatData[i]);
																															}
    printf("\n\r");
}
else
{
    printf("读取原始的前1个扇区数据失败！\n");
    Error_Handler();
}
#endif
  /* USER CODE END 2 */

  /* Infinite loop */
  /* USER CODE BEGIN WHILE */
	//输入序列
		Start_TIM4();  // 启动定时器
		printf("Begin-measure time\r\n");
	


		int res = 0; // 初始化结果
		res=transformer_net();
		
		uint32_t end_time = Get_TIM4_Counter(); 
		Stop_TIM4();  // 停止定时器
		printf("end-time:%u\r\n",end_time);
	// 计算运行时间，考虑定时器溢出的情况
    uint32_t elapsed_time_us;

		elapsed_time_us = overflow_count * (htim4.Init.Period + 1) + end_time;  // 无溢出
		printf("overflow_count(s):%u\r\n",overflow_count);
		// 转换为毫秒

    uint32_t elapsed_time_ms = elapsed_time_us / 10;  // 因为定时器频率为10kHz，每个计数周期为0.1毫秒(100us)
		printf("Use_time (ms): %u\r\n", elapsed_time_ms);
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
	HAL_GPIO_WritePin(GPIOC,GPIO_PIN_13,GPIO_PIN_RESET);
	HAL_Delay(1000);
	HAL_GPIO_WritePin(GPIOC,GPIO_PIN_13,GPIO_PIN_SET);
	HAL_Delay(1000);
  }
  /* USER CODE END 3 */
}

/**
  * @brief System Clock Configuration
  * @retval None
  */
void SystemClock_Config(void)
{
  RCC_OscInitTypeDef RCC_OscInitStruct = {0};
  RCC_ClkInitTypeDef RCC_ClkInitStruct = {0};

  /** Initializes the RCC Oscillators according to the specified parameters
  * in the RCC_OscInitTypeDef structure.
  */
  RCC_OscInitStruct.OscillatorType = RCC_OSCILLATORTYPE_HSE;
  RCC_OscInitStruct.HSEState = RCC_HSE_ON;
  RCC_OscInitStruct.HSEPredivValue = RCC_HSE_PREDIV_DIV1;
  RCC_OscInitStruct.HSIState = RCC_HSI_ON;
  RCC_OscInitStruct.PLL.PLLState = RCC_PLL_ON;
  RCC_OscInitStruct.PLL.PLLSource = RCC_PLLSOURCE_HSE;
  RCC_OscInitStruct.PLL.PLLMUL = RCC_PLL_MUL9;
  if (HAL_RCC_OscConfig(&RCC_OscInitStruct) != HAL_OK)
  {
    Error_Handler();
  }

  /** Initializes the CPU, AHB and APB buses clocks
  */
  RCC_ClkInitStruct.ClockType = RCC_CLOCKTYPE_HCLK|RCC_CLOCKTYPE_SYSCLK
                              |RCC_CLOCKTYPE_PCLK1|RCC_CLOCKTYPE_PCLK2;
  RCC_ClkInitStruct.SYSCLKSource = RCC_SYSCLKSOURCE_PLLCLK;
  RCC_ClkInitStruct.AHBCLKDivider = RCC_SYSCLK_DIV1;
  RCC_ClkInitStruct.APB1CLKDivider = RCC_HCLK_DIV2;
  RCC_ClkInitStruct.APB2CLKDivider = RCC_HCLK_DIV1;

  if (HAL_RCC_ClockConfig(&RCC_ClkInitStruct, FLASH_LATENCY_2) != HAL_OK)
  {
    Error_Handler();
  }
}

/* USER CODE BEGIN 4 */

/* USER CODE END 4 */

/**
  * @brief  This function is executed in case of error occurrence.
  * @retval None
  */
void Error_Handler(void)
{
  /* USER CODE BEGIN Error_Handler_Debug */
  /* User can add his own implementation to report the HAL error return state */
  __disable_irq();
  while (1)
  {
  }
  /* USER CODE END Error_Handler_Debug */
}

#ifdef  USE_FULL_ASSERT
/**
  * @brief  Reports the name of the source file and the source line number
  *         where the assert_param error has occurred.
  * @param  file: pointer to the source file name
  * @param  line: assert_param error line source number
  * @retval None
  */
void assert_failed(uint8_t *file, uint32_t line)
{
  /* USER CODE BEGIN 6 */
  /* User can add his own implementation to report the file name and line number,
     ex: printf("Wrong parameters value: file %s on line %d\r\n", file, line) */
  /* USER CODE END 6 */
}
#endif /* USE_FULL_ASSERT */
