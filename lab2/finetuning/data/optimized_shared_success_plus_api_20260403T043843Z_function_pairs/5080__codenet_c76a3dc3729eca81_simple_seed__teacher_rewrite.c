/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5080
 * Dataset record id: teacher::codenet_c76a3dc3729eca81_simple_seed::grounded_direct_v1
 * sample_id: codenet_c76a3dc3729eca81_simple_seed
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
int is_prime_from_array(const int *values, int idx) {
    int n = values[idx];
    if (n <= 1) return 0;
    if (n == 2) return 1;
    if ((n % 2) == 0) return 0;
    for (int i = 3; i * i <= n; i += 2) {
        if ((n % i) == 0) return 0;
    }
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int is_prime_from_array(const int *values, int idx)
{
    int n = values[idx];
    if (n <= 1) return 0;
    if (n == 2) return 1;
    if ((n & 1) == 0) return 0;

    int limit = (int)__builtin_sqrt((double)n);
    while ((int64_t)limit * (int64_t)limit > (int64_t)n) {
        --limit;
    }
    if ((limit & 1) == 0) {
        --limit;
    }
    if (limit < 3) {
        return 1;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    int32_t offsets[vlmax];
    for (size_t k = 0; k < vlmax; ++k) {
        offsets[k] = (int32_t)(2u * (uint32_t)k);
    }

    int d = 3;
    while (d <= limit) {
        size_t remaining = (size_t)((limit - d) / 2 + 1);
        size_t vl = __riscv_vsetvl_e32m1(remaining);

        vint32m1_t voff = __riscv_vle32_v_i32m1(offsets, vl);
        vint32m1_t vdiv = __riscv_vadd_vx_i32m1(voff, (int32_t)d, vl);
        vint32m1_t vn = __riscv_vmv_v_x_i32m1(n, vl);
        vint32m1_t vrem = __riscv_vrem_vv_i32m1(vn, vdiv, vl);

        vbool32_t is_zero = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
        if (__riscv_vcpop_m_b32(is_zero, vl) != 0) {
            return 0;
        }

        d += (int)(2 * vl);
    }

    return 1;
}
