/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2401
 * Dataset record id: teacher::codenet_571c8b1218927610_simple_seed::grounded_direct_v1
 * sample_id: codenet_571c8b1218927610_simple_seed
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
void calc_candidate_scores_fp(const long long *restrict candidates, int n, double *restrict keys, long long *restrict values)
{
    for (int i = 0; i < n; ++i) {
        const long long cand = candidates[i];

        double sum = 0.0;
        unsigned long long x;

        if (cand < 0) {
            sum += -3.0; /* '-' - '0' */
            x = 0ull - (unsigned long long)cand; /* abs(cand) without overflow */
        } else {
            x = (unsigned long long)cand;
        }

        while (x != 0ull) {
            sum += (double)(x % 10ull);
            x /= 10ull;
        }

        keys[i] = -(double)cand / sum;
        values[i] = -cand;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void calc_candidate_scores_fp(const long long *restrict candidates, int n, double *restrict keys, long long *restrict values)
{
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        vint64m1_t vcand = __riscv_vle64_v_i64m1((const int64_t *)(const void *)(candidates + i), vl);

        /* vsign = 0 for non-negative, -1 for negative */
        vint64m1_t vsign = __riscv_vsra_vx_i64m1(vcand, 63, vl);

        /* abs(cand) as unsigned without overflow: (cand ^ sign) - sign */
        vint64m1_t vxor = __riscv_vxor_vv_i64m1(vcand, vsign, vl);
        vint64m1_t vabs_i = __riscv_vsub_vv_i64m1(vxor, vsign, vl);
        vuint64m1_t vx = __riscv_vreinterpret_v_i64m1_u64m1(vabs_i);

        vuint64m1_t vsum_u = __riscv_vmv_v_x_u64m1(0, vl);
        for (;;) {
            vbool64_t m = __riscv_vmsne_vx_u64m1_b64(vx, 0ull, vl);
            if (__riscv_vcpop_m_b64(m, vl) == 0) {
                break;
            }
            vuint64m1_t vrem = __riscv_vremu_vx_u64m1(vx, 10ull, vl);
            vsum_u = __riscv_vadd_vv_u64m1(vsum_u, vrem, vl);
            vx = __riscv_vdivu_vx_u64m1(vx, 10ull, vl);
        }

        /* sum = digit_sum + (cand < 0 ? -3 : 0) */
        vint64m1_t vsum_i = __riscv_vreinterpret_v_u64m1_i64m1(vsum_u);
        vint64m1_t vadj = __riscv_vand_vx_i64m1(vsign, -3ll, vl);
        vsum_i = __riscv_vadd_vv_i64m1(vsum_i, vadj, vl);

        vfloat64m1_t vsum_f = __riscv_vfcvt_f_x_v_f64m1(vsum_i, vl);
        vfloat64m1_t vcand_f = __riscv_vfcvt_f_x_v_f64m1(vcand, vl);
        vfloat64m1_t vnegcand_f = __riscv_vfmul_vf_f64m1(vcand_f, -1.0, vl);
        vfloat64m1_t vkeys = __riscv_vfdiv_vv_f64m1(vnegcand_f, vsum_f, vl);
        __riscv_vse64_v_f64m1(keys + i, vkeys, vl);

        vint64m1_t vzero_i = __riscv_vmv_v_x_i64m1(0, vl);
        vint64m1_t vvals = __riscv_vsub_vv_i64m1(vzero_i, vcand, vl);
        __riscv_vse64_v_i64m1((int64_t *)(const void *)(values + i), vvals, vl);

        i += (int)vl;
    }
}
