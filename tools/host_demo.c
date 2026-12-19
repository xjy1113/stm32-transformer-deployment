/* Run the H743 model on one bundled I/Q example, without the board support package. */
#include <math.h>
#include <stdio.h>
#include "param.h"
#include "imgdata.h"
#include "transformer_net.h"
#include "position_encoding.h"

extern float input_projection_weight[32][2];
extern float input_projection_bias[32];

int main(void) {
    static float projected[TimeSteps][Features];
    float *x[TimeSteps], *w[Features], *z[TimeSteps];
    const char *labels[] = {"16QAM", "4ASK", "8PSK", "QPSK"};
    sequenceSize in = {TimeSteps, 2}, out = {TimeSteps, Features};
    for (int t = 0; t < TimeSteps; ++t) {
        x[t] = input_3[t];
        z[t] = projected[t];
    }
    for (int d = 0; d < Features; ++d) w[d] = input_projection_weight[d];
    LinearFNN(x, in, z, out, w, input_projection_bias);
    if (init_positional_encoding(TimeSteps, Features)) return 1;
    for (int t = 0; t < TimeSteps; ++t)
        for (int d = 0; d < Features; ++d)
            z[t][d] = z[t][d] * sqrt(Features) + positional_enc[t][d];
    free_positional_encoding(TimeSteps);
    int label = transformer_net(z, out);
    if (label < 0 || label >= 4) return 2;
    printf("input_3: class=%d (%s)\n", label, labels[label]);
    return 0;
}
