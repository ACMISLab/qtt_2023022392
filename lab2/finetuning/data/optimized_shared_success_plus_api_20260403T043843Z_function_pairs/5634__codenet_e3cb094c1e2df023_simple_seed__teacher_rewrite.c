/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5634
 * Dataset record id: teacher::codenet_e3cb094c1e2df023_simple_seed::grounded_direct_v1
 * sample_id: codenet_e3cb094c1e2df023_simple_seed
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
void simple_seed(int N, int *restrict a, int *restrict b) {
    if (N <= 0) {
        return;
    }

    a[0] = 0;
    b[0] = 0;

    for (int i = 1, d = 1; d < N; ++i, d += i * (i + 1) / 2) {
        for (int j = d; j < N; ++j) {
            int av = a[j - d] + 1;
            a[j] = (av < a[j]) ? av : a[j];

            int bv = b[j - d] + 1;
            int bmin = (bv < b[j]) ? bv : b[j];
            b[j] = (d & 1) ? bmin : b[j];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int N, int *restrict a, int *restrict b)
{
    if (N <= 0) {
        return;
    }

    a[0] = 0;
    b[0] = 0;

    for (int i = 1, d = 1; d < N; ) {
        for (int j = d; j < N; ) {
            size_t avl = (size_t)(N - j);
            size_t cap = (size_t)d;
            if (avl > cap) avl = cap;
            size_t vl = __riscv_vsetvl_e32m1(avl);

            const int32_t *asrc = (const int32_t *)(a + (j - d));
            const int32_t *adst = (const int32_t *)(a + j);
            vint32m1_t va_src = __riscv_vle32_v_i32m1(asrc, vl);
            vint32m1_t va_dst = __riscv_vle32_v_i32m1(adst, vl);
            vint32m1_t va_inc = __riscv_vadd_vx_i32m1(va_src, 1, vl);
            vint32m1_t va_new = __riscv_vmin_vv_i32m1(va_inc, va_dst, vl);
            __riscv_vse32_v_i32m1((int32_t *)(a + j), va_new, vl);

            if (d & 1) {
                const int32_t *bsrc = (const int32_t *)(b + (j - d));
                const int32_t *bdst = (const int32_t *)(b + j);
                vint32m1_t vb_src = __riscv_vle32_v_i32m1(bsrc, vl);
                vint32m1_t vb_dst = __riscv_vle32_v_i32m1(bdst, vl);
                vint32m1_t vb_inc = __riscv_vadd_vx_i32m1(vb_src, 1, vl);
                vint32m1_t vb_new = __riscv_vmin_vv_i32m1(vb_inc, vb_dst, vl);
                __riscv_vse32_v_i32m1((int32_t *)(b + j), vb_new, vl);
            }

            j += (int)vl;
        }

        ++i;
        d += i * (i + 1) / 2;
    }
}
