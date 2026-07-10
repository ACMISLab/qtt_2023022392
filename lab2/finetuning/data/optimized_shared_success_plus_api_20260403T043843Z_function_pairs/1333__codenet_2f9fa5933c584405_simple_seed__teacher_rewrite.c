/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1333
 * Dataset record id: teacher::codenet_2f9fa5933c584405_simple_seed::grounded_direct_v1
 * sample_id: codenet_2f9fa5933c584405_simple_seed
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
void init_flag(int n, _Bool flag[n][n]) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            flag[i][j] = 1;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_flag(int n, _Bool flag[n][n])
{
    if (n <= 0) {
        return;
    }

    size_t nn = (size_t)n;
    size_t total = nn * nn;

    unsigned char *dst = (unsigned char *)(void *)&flag[0][0];

    size_t i = 0;
    while (i < total) {
        size_t vl = __riscv_vsetvl_e8m8(total - i);
        vuint8m8_t v = __riscv_vmv_v_x_u8m8((uint8_t)1, vl);
        __riscv_vse8_v_u8m8(dst + i, v, vl);
        i += vl;
    }
}
