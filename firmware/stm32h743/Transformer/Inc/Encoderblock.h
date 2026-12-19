//
// Created on 2023/8/10 (author name unreadable in source).
//

#ifndef AI_C_CNNNET_H
#define AI_C_CNNNET_H

#include "malloc_free.h"
//#include "transformerparams.h"
#include "transformer.h"

#include "FFN.h"

//void transformer_encoder(float** Q, sequenceSize QSize, float** K, sequenceSize KSize, float** V, sequenceSize VSize,
//                        float** sequenceSpace, sequenceSize spaceSize);
void transformer_encoder(float** Q, sequenceSize QSize, float** K, sequenceSize KSize, float** V, sequenceSize VSize,
                         float** sequenceSpace, sequenceSize spaceSize,float** outputspace);


#endif //AI_C_CNNNET_H
