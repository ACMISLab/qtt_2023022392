/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6656
 * Dataset record id: teacher::codenet_06cf4d9728856c1e_simple_seed::grounded_direct_v1
 * sample_id: codenet_06cf4d9728856c1e_simple_seed
 * split: val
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
void sep(long *restrict b, long x, long L) {
    long i;
    for (i = 0; x >= 10; b[i] = x % 10, x /= 10, i++) {
    }
    b[i++] = x;
    while (i < L) {
        b[i++] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sep(long *restrict b, long x, long L)
{
    long i = 0;
    for (; x >= 10; ++i) {
        b[i] = x % 10;
        x /= 10;
    }
    b[i++] = x;

    if (i < L) {
        size_t vlmax = __riscv_vsetvlmax_e64m1();
        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
        size_t n = (size_t)(L - i);
        int64_t *dst = (int64_t *)(b + i);
        while (n) {
            size_t vl = __riscv_vsetvl_e64m1(n);
            __riscv_vse64_v_i64m1(dst, vzero, vl);
            dst += vl;
            n -= vl;
        }
    }
}
