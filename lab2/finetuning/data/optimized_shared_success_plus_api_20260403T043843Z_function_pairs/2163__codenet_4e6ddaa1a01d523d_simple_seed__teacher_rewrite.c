/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2163
 * Dataset record id: teacher::codenet_4e6ddaa1a01d523d_simple_seed::grounded_direct_v1
 * sample_id: codenet_4e6ddaa1a01d523d_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_int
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
void era(_Bool *restrict pr, int max) {
    for (int i = 0; i < max; ++i) {
        pr[i] = (i >= 2);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void era(_Bool *restrict pr, int max)
{
    if (max <= 0) return;

    unsigned char *p = (unsigned char *)pr;

    if (max > 0) p[0] = 0;
    if (max > 1) p[1] = 0;

    int i = 2;
    while (i < max) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(max - i));
        vuint8m1_t vone = __riscv_vmv_v_x_u8m1(1, vl);
        __riscv_vse8_v_u8m1(p + i, vone, vl);
        i += (int)vl;
    }
}
