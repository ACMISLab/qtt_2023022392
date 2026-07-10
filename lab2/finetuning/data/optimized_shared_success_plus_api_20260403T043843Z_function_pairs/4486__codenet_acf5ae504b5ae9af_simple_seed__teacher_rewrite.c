/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4486
 * Dataset record id: teacher::codenet_acf5ae504b5ae9af_simple_seed::grounded_direct_v1
 * sample_id: codenet_acf5ae504b5ae9af_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_int
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
int init_flag_and_push_start(int max_wh, int sx, int sy, _Bool flag[max_wh][max_wh], int queue_x[], int queue_y[]) {
    int ans = 0;
    for (int i = 0; i < max_wh; ++i) {
        for (int j = 0; j < max_wh; ++j) {
            flag[i][j] = 1;
        }
    }
    queue_x[0] = sx;
    queue_y[0] = sy;
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int init_flag_and_push_start(int max_wh, int sx, int sy, _Bool flag[max_wh][max_wh], int queue_x[], int queue_y[])
{
    int ans = 0;

    if (max_wh > 0) {
        size_t nbytes = (size_t)max_wh * (size_t)max_wh;
        unsigned char *p = (unsigned char *)(void *)flag;
        size_t k = 0;
        while (k < nbytes) {
            size_t vl = __riscv_vsetvl_e8m8(nbytes - k);
            vuint8m8_t ones = __riscv_vmv_v_x_u8m8((unsigned char)1, vl);
            __riscv_vse8_v_u8m8(p + k, ones, vl);
            k += vl;
        }
    }

    queue_x[0] = sx;
    queue_y[0] = sy;
    return ans;
}
