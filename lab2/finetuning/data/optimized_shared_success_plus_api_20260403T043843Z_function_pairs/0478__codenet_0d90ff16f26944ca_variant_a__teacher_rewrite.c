/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0478
 * Dataset record id: teacher::codenet_0d90ff16f26944ca_variant_a::grounded_direct_v1
 * sample_id: codenet_0d90ff16f26944ca_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int stride_flagged_sum(const int *x, int *flag, int n, int k, int delta)
{
    int sum = 0;
    if (n <= 0) return 0;
    if (k < 1) k = 1;
    if (k >= n) k = n - 1;

    for (int i = 1; i <= k; ++i) {
        if (flag[i] == 0) {
            int step = 2 * i + 1;
            long long start_ll = (long long)i * (long long)i;
            if (start_ll >= n) continue;

            for (int j = (int)start_ll; j < n; j += step) {
                int diff = x[j] - x[i];
                if (diff > delta) {
                    flag[j] = 1;
                } else if (diff < -delta && flag[j] == 0) {
                    flag[j] = -1;
                }
            }
        }
    }

    for (int t = 0; t < n; ++t) {
        if (flag[t] == 0) {
            sum += x[t];
        } else if (flag[t] > 0) {
            sum -= x[t];
        } else {
            sum += x[t] / 2;
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_flagged_sum(const int *x, int *flag, int n, int k, int delta)
{
    if (n <= 0) return 0;
    if (k < 1) k = 1;
    if (k >= n) k = n - 1;

    for (int i = 1; i <= k; ++i) {
        if (flag[i] == 0) {
            int step = 2 * i + 1;
            long long start_ll = (long long)i * (long long)i;
            if (start_ll >= (long long)n) continue;

            for (int j = (int)start_ll; j < n; j += step) {
                int diff = x[j] - x[i];
                if (diff > delta) {
                    flag[j] = 1;
                } else if (diff < -delta && flag[j] == 0) {
                    flag[j] = -1;
                }
            }
        }
    }

    size_t vlmax = __riscv_vsetvl_e64m2((size_t)-1);
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int t = 0; t < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - t));
        vint32m1_t vx = __riscv_vle32_v_i32m1(x + t, vl);
        vint32m1_t vf = __riscv_vle32_v_i32m1(flag + t, vl);

        vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(vf, 0, vl);
        vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vf, 0, vl);

        vint32m1_t vres = vx;

        vint32m1_t vnegx = __riscv_vneg_v_i32m1(vx, vl);
        vres = __riscv_vmerge_vvm_i32m1(vres, vnegx, m_pos, vl);

        vbool32_t m_xneg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl);
        vint32m1_t vplus1 = __riscv_vadd_vx_i32m1(vx, 1, vl);
        vint32m1_t vadj = __riscv_vmerge_vvm_i32m1(vx, vplus1, m_xneg, vl);
        vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vadj, 1, vl);
        vres = __riscv_vmerge_vvm_i32m1(vres, vhalf, m_neg, vl);

        vint64m2_t vres64 = __riscv_vsext_vf2_i64m2(vres, vl);
        vsum = __riscv_vadd_vv_i64m2(vsum, vres64, vl);
        t += (int)vl;
    }

    size_t vl1 = __riscv_vsetvl_e64m1(1);
    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl1);
    vint64m1_t vreduced = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero, vlmax);
    int64_t sum64 = 0;
    __riscv_vse64_v_i64m1(&sum64, vreduced, vl1);
    return (int)sum64;
}
