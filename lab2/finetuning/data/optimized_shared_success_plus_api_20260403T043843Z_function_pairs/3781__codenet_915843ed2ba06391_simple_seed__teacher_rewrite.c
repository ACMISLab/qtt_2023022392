/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3781
 * Dataset record id: teacher::codenet_915843ed2ba06391_simple_seed::grounded_direct_v1
 * sample_id: codenet_915843ed2ba06391_simple_seed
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
int is_prime_from_odd_divisors(int n, const int *odd_divisors, int divisor_count) {
    if (n == 2) return 1;
    if (n < 2 || (n % 2) == 0) return 0;
    int composite = 0;
    for (int i = 0; i < divisor_count; ++i) {
        int d = odd_divisors[i];
        composite |= (d >= 3) && ((long long)d * (long long)d <= (long long)n) && ((n % d) == 0);
    }
    return composite == 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int is_prime_from_odd_divisors(int n, const int *odd_divisors, int divisor_count)
{
    if (n == 2) return 1;
    if (n < 2 || (n % 2) == 0) return 0;

    if (odd_divisors == 0 || divisor_count <= 0) return 1;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)divisor_count);
    if (vlmax == 0) return 1;

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vbool32_t any = __riscv_vmsne_vx_i32m1_b32(vzero, 0, vlmax);
    vint32m1_t vn = __riscv_vmv_v_x_i32m1(n, vlmax);

    int i = 0;
    int vec_end = (divisor_count / (int)vlmax) * (int)vlmax;
    for (; i < vec_end; i += (int)vlmax) {
        vint32m1_t vd = __riscv_vle32_v_i32m1((const int32_t *)(odd_divisors + i), vlmax);
        vbool32_t d_ge3 = __riscv_vmsge_vx_i32m1_b32(vd, 3, vlmax);
        vint64m2_t d2 = __riscv_vwmul_vv_i64m2(vd, vd, vlmax);
        vbool32_t d2_le_n = __riscv_vmsle_vx_i64m2_b32(d2, (long long)n, vlmax);
        vbool32_t pre = __riscv_vmand_mm_b32(d_ge3, d2_le_n, vlmax);

        vint32m1_t rem = __riscv_vrem_vv_i32m1_m(pre, vn, vd, vlmax);
        vbool32_t rem_zero = __riscv_vmseq_vx_i32m1_b32(rem, 0, vlmax);
        vbool32_t comp = __riscv_vmand_mm_b32(rem_zero, pre, vlmax);
        any = __riscv_vmor_mm_b32(any, comp, vlmax);
    }

    int composite = (__riscv_vcpop_m_b32(any, vlmax) != 0);
    for (; i < divisor_count; ++i) {
        int d = odd_divisors[i];
        composite |= (d >= 3) && ((long long)d * (long long)d <= (long long)n) && ((n % d) == 0);
    }

    return composite == 0;
}
