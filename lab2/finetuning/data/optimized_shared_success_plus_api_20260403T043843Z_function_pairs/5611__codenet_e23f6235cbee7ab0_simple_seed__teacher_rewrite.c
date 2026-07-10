/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5611
 * Dataset record id: teacher::codenet_e23f6235cbee7ab0_simple_seed::grounded_direct_v1
 * sample_id: codenet_e23f6235cbee7ab0_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_fp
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
double codenet_simple_seed_fp_v1_simple_seed(const float *restrict need_base, int n, int k) {
    double pow(double, double);

    if (n <= 0) return 0.0;

    double first_part = 1.0 / (double)n;

    double total = 0.0;
    for (int i = 1; i <= n; i++) {
        int heads_needed = (int)need_base[i] + k;
        double second_part = pow(0.5, (double)heads_needed);
        total += second_part;
    }

    return first_part * total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1_simple_seed(const float *restrict need_base, int n, int k)
{
    if (n <= 0) return 0.0;

    const double first_part = 1.0 / (double)n;

    size_t vlmax = __riscv_vsetvl_e64m2((size_t)n);
    vfloat64m2_t vsum = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

    for (int i = 1; i <= n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i + 1));

        vfloat32m1_t vneed = __riscv_vle32_v_f32m1(need_base + i, vl);
        vint32m1_t vheads = __riscv_vfcvt_rtz_x_f_v_i32m1(vneed, vl);
        vheads = __riscv_vadd_vx_i32m1(vheads, k, vl);

        vbool32_t m_over = __riscv_vmslt_vx_i32m1_b32(vheads, -1023, vl);
        vbool32_t m_norm_lo = __riscv_vmsge_vx_i32m1_b32(vheads, -1023, vl);
        vbool32_t m_norm_hi = __riscv_vmsle_vx_i32m1_b32(vheads, 1022, vl);
        vbool32_t m_norm = __riscv_vmand_mm_b32(m_norm_lo, m_norm_hi, vl);
        vbool32_t m_sub_lo = __riscv_vmsgt_vx_i32m1_b32(vheads, 1022, vl);
        vbool32_t m_sub_hi = __riscv_vmsle_vx_i32m1_b32(vheads, 1074, vl);
        vbool32_t m_sub = __riscv_vmand_mm_b32(m_sub_lo, m_sub_hi, vl);

        vint64m2_t vheads64 = __riscv_vsext_vf2_i64m2(vheads, vl);

        vint64m2_t vexp = __riscv_vrsub_vx_i64m2(vheads64, 1023, vl);
        vuint64m2_t vbits_norm = __riscv_vsll_vx_u64m2(__riscv_vreinterpret_v_i64m2_u64m2(vexp), 52, vl);

        vint64m2_t vsh = __riscv_vrsub_vx_i64m2(vheads64, 1074, vl);
        vuint64m2_t vone = __riscv_vmv_v_x_u64m2(1ULL, vl);
        vuint64m2_t vbits_sub = __riscv_vsll_vv_u64m2(vone, __riscv_vreinterpret_v_i64m2_u64m2(vsh), vl);

        vuint64m2_t vbits = __riscv_vmv_v_x_u64m2(0ULL, vl);
        vbits = __riscv_vmerge_vvm_u64m2(vbits, vbits_norm, m_norm, vl);
        vbits = __riscv_vmerge_vvm_u64m2(vbits, vbits_sub, m_sub, vl);
        vuint64m2_t vinf = __riscv_vmv_v_x_u64m2(0x7ff0000000000000ULL, vl);
        vbits = __riscv_vmerge_vvm_u64m2(vbits, vinf, m_over, vl);

        vfloat64m2_t vval = __riscv_vreinterpret_v_u64m2_f64m2(vbits);
        vsum = __riscv_vfadd_vv_f64m2(vsum, vval, vl);

        i += (int)vl;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m2_f64m1(vsum, vzero, vlmax);
    double total_buf[1];
    __riscv_vse64_v_f64m1(total_buf, vred, 1);

    return first_part * total_buf[0];
}
