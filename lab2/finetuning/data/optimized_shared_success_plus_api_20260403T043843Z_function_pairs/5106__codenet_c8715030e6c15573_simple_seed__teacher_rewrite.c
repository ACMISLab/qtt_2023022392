/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5106
 * Dataset record id: teacher::codenet_c8715030e6c15573_simple_seed::grounded_direct_v1
 * sample_id: codenet_c8715030e6c15573_simple_seed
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
void codenet_simple_seed_fp_v1_simple_seed(const long long *restrict candidates,
                                           double *restrict out_key,
                                           long long *restrict out_neg_candidate,
                                           int n) {
    for (int i = 0; i < n; ++i) {
        long long candidate = candidates[i];
        unsigned long long x = (candidate < 0) ? (unsigned long long)(-candidate) : (unsigned long long)candidate;

        long double sum = 0.0L;
        while (x > 0ULL) {
            sum += (long double)(x % 10ULL);
            x /= 10ULL;
        }

        out_key[i] = -(double)((long double)candidate / sum);
        out_neg_candidate[i] = -candidate;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1_simple_seed(const long long *restrict candidates, double *restrict out_key, long long *restrict out_neg_candidate, int n)
{
    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        vint64m1_t vc = __riscv_vle64_v_i64m1((const int64_t *)(candidates + i), vl);
        vint64m1_t vneg = __riscv_vneg_v_i64m1(vc, vl);
        __riscv_vse64_v_i64m1((int64_t *)(out_neg_candidate + i), vneg, vl);

        vint64m1_t sign = __riscv_vsra_vx_i64m1(vc, 63, vl);
        vint64m1_t vx = __riscv_vxor_vv_i64m1(vc, sign, vl);
        vx = __riscv_vsub_vv_i64m1(vx, sign, vl);

        vint64m1_t vsum = __riscv_vmv_v_x_i64m1(0, vl);
        while (1) {
            vbool64_t active_mask = __riscv_vmsne_vx_i64m1_b64(vx, 0, vl);
            size_t active = __riscv_vcpop_m_b64(active_mask, vl);
            if (active == 0) {
                break;
            }

            vint64m1_t digit = __riscv_vrem_vx_i64m1(vx, 10, vl);
            vsum = __riscv_vadd_vv_i64m1(vsum, digit, vl);
            vx = __riscv_vdiv_vx_i64m1(vx, 10, vl);
        }

        long long sums[vl];
        __riscv_vse64_v_i64m1((int64_t *)sums, vsum, vl);

        for (size_t k = 0; k < vl; ++k) {
            long long candidate = candidates[i + (int)k];
            long long sum = sums[k];
            out_key[i + (int)k] = -(double)((long double)candidate / (long double)sum);
        }

        i += (int)vl;
    }
}
