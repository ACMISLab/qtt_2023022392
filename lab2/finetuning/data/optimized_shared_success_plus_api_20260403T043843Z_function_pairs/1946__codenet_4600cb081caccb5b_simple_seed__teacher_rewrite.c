/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1946
 * Dataset record id: teacher::codenet_4600cb081caccb5b_simple_seed::grounded_direct_v1
 * sample_id: codenet_4600cb081caccb5b_simple_seed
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
void era_step(int factor, int limit, unsigned char *prime) {
    for (int j = factor + factor; j <= limit; j += factor) {
        prime[j] = (unsigned char)(prime[j] | 1u);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void era_step(int factor, int limit, unsigned char *prime)
{
    int j = factor + factor;
    if (j > limit) return;

    if (factor == 1) {
        uint8_t *p1 = (uint8_t *)prime + (ptrdiff_t)j;
        size_t avl1 = (size_t)((limit - j) + 1);

        while (avl1) {
            size_t vl = __riscv_vsetvl_e8m1(avl1);
            vuint8m1_t v = __riscv_vle8_v_u8m1((const uint8_t *)p1, vl);
            v = __riscv_vor_vx_u8m1(v, (uint8_t)1, vl);
            __riscv_vse8_v_u8m1(p1, v, vl);
            p1 += vl;
            avl1 -= vl;
        }
        return;
    }

    ptrdiff_t stride = (ptrdiff_t)factor;
    long long count_ll = ((long long)limit - (long long)j) / (long long)factor + 1;
    size_t avl = (size_t)count_ll;

    uint8_t *p = (uint8_t *)prime + (ptrdiff_t)j;

    while (avl) {
        size_t vl = __riscv_vsetvl_e8m1(avl);
        vuint8m1_t v = __riscv_vlse8_v_u8m1((const uint8_t *)p, stride, vl);
        v = __riscv_vor_vx_u8m1(v, (uint8_t)1, vl);
        __riscv_vsse8_v_u8m1(p, stride, v, vl);
        p += (ptrdiff_t)vl * stride;
        avl -= vl;
    }
}
