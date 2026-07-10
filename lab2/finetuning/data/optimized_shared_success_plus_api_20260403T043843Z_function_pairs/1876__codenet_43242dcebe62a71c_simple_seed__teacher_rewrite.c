/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1876
 * Dataset record id: teacher::codenet_43242dcebe62a71c_simple_seed::grounded_direct_v1
 * sample_id: codenet_43242dcebe62a71c_simple_seed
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
void sieve_mark(int *p, int M) {
    int i, j;
    for (i = 0; i < M; ++i) {
        p[i] = 1;
    }
    if (M > 0) p[0] = 0;
    if (M > 1) p[1] = 0;
    for (i = 0; i < M; ++i) {
        if (p[i]) {
            for (j = 2; i * j < M; ++j) {
                p[i * j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_mark(int *p, int M)
{
    if (M <= 0) {
        return;
    }

    int32_t *p32 = (int32_t *)p;

    for (int i = 0; i < M;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(M - i));
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1(p32 + i, vone, vl);
        i += (int)vl;
    }

    p[0] = 0;
    if (M > 1) {
        p[1] = 0;
    }

    for (int i = 0; i < M; ++i) {
        if (p[i]) {
            int step = i;
            int idx = step + step;
            if (step <= 1 || idx >= M) {
                continue;
            }

            ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int32_t);
            size_t count = (size_t)((M - idx + step - 1) / step);
            size_t pos = 0;
            while (pos < count) {
                size_t vl = __riscv_vsetvl_e32m1(count - pos);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1(p32 + idx + (int)(pos * (size_t)step), byte_stride, vzero, vl);
                pos += vl;
            }
        }
    }
}
