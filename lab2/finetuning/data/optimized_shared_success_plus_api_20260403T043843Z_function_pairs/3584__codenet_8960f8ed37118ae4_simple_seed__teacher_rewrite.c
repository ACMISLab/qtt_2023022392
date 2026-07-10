/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3584
 * Dataset record id: teacher::codenet_8960f8ed37118ae4_simple_seed::grounded_direct_v1
 * sample_id: codenet_8960f8ed37118ae4_simple_seed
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
void primes(int n, int *restrict p) {
    if (n <= 0) return;
    p[0] = 0;
    if (n == 1) return;
    p[1] = 0;
    for (int i = 2; i < n; ++i) {
        p[i] = i;
    }
    for (int i = 2; i * i < n; ++i) {
        if (p[i] != 0) {
            for (int j = i * i; j < n; j += i) {
                p[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void primes(int n, int *restrict p)
{
    if (n <= 0) return;
    p[0] = 0;
    if (n == 1) return;
    p[1] = 0;

    int32_t idx_base[256];
    for (int k = 0; k < 256; ++k) idx_base[k] = (int32_t)k;

    int32_t *p32 = (int32_t *)p;
    if (n > 2) {
        for (int i = 2; i < n; ) {
            size_t avl = (size_t)(n - i);
            if (avl > (size_t)256) avl = (size_t)256;
            size_t vl = __riscv_vsetvl_e32m1(avl);
            vint32m1_t vid = __riscv_vle32_v_i32m1(idx_base, vl);
            vint32m1_t vout = __riscv_vadd_vx_i32m1(vid, (int32_t)i, vl);
            __riscv_vse32_v_i32m1(p32 + i, vout, vl);
            i += (int)vl;
        }
    }

    for (int i = 2; (int64_t)i * (int64_t)i < (int64_t)n; ++i) {
        if (p32[i] != 0) {
            int j = i * i;
            ptrdiff_t byte_stride = (ptrdiff_t)i * (ptrdiff_t)sizeof(int32_t);
            while (j < n) {
                size_t remaining = (size_t)(n - j);
                size_t count = (remaining + (size_t)i - 1) / (size_t)i;
                size_t vl = __riscv_vsetvl_e32m1(count);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1(p32 + j, byte_stride, vzero, vl);
                j += (int)vl * i;
            }
        }
    }
}
