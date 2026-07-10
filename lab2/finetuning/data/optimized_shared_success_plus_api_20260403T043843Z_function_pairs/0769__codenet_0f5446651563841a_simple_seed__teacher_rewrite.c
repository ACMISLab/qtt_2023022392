/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0769
 * Dataset record id: teacher::codenet_0f5446651563841a_simple_seed::grounded_direct_v1
 * sample_id: codenet_0f5446651563841a_simple_seed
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
void simple_seed(int n, int *restrict p) {
    int i, j;
    p[0] = 0;
    p[1] = 0;
    for (i = 2; i <= n; ++i) {
        p[i] = 1;
    }
    for (i = 2; i <= n / i; ++i) {
        if (p[i]) {
            for (j = i * 2; j <= n; j += i) {
                p[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
#include <riscv_vector.h>

#include <stddef.h>
#include <stdint.h>

void simple_seed(int n, int *restrict p)
{
    p[0] = 0;
    p[1] = 0;

    for (int i = 2; i <= n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i + 1));
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(p + i), vone, vl);
        i += (int)vl;
    }

    for (int i = 2; i <= n / i; ++i) {
        if (p[i]) {
            int j = i * 2;
            ptrdiff_t stride_bytes = (ptrdiff_t)i * (ptrdiff_t)sizeof(*p);
            while (j <= n) {
                int remaining = (n - j) / i + 1;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1((int32_t *)(p + j), stride_bytes, vzero, vl);
                j += (int)vl * i;
            }
        }
    }
}
