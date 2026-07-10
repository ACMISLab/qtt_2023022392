/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6303
 * Dataset record id: teacher::codenet_2153183557ed2e9c_simple_seed::skeleton_first_v1
 * sample_id: codenet_2153183557ed2e9c_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void sieve_mark_step(_Bool *p, int max, int i) {
    for (int j = i + i; i > 1 && j <= max; j += i) {
        p[j] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_mark_step(_Bool *p, int max, int i)
{
    if (i <= 1) {
        return;
    }

    int j = i + i;
    if (j > max) {
        return;
    }

    unsigned char *pb = (unsigned char *)p;
    const ptrdiff_t stride = (ptrdiff_t)i;

    while (j <= max) {
        size_t remain = (size_t)((max - j) / i + 1);
        size_t vl = __riscv_vsetvl_e8m1(remain);

        vuint8m1_t vz = __riscv_vmv_v_x_u8m1(0, vl);
        __riscv_vsse8_v_u8m1(pb + (size_t)j, stride, vz, vl);

        j += (int)(vl * (size_t)i);
    }
}
