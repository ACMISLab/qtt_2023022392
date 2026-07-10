/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1956
 * Dataset record id: teacher::codenet_46b91860234b91d8_variant_a::grounded_direct_v1
 * sample_id: codenet_46b91860234b91d8_variant_a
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
int reduce_strided_window_update(const int *src, int *dst, int n, int stride, int max_back, int gate)
{
    int changed = 0;

    if (src == 0 || dst == 0 || n <= 0 || stride <= 0 || max_back < 0) {
        return 0;
    }

    for (int j = 0; j < n; ++j) {
        int acc = 0;
        int w = 1;

        for (int k = 0; k <= max_back; ++k) {
            int idx = j - k * stride;
            if (idx < 0) {
                break;
            }

            int v = src[idx];
            if (v >= gate) {
                acc += v * w;
            } else {
                acc += v;
            }
            ++w;
        }

        if (acc > dst[j]) {
            dst[j] = acc;
            ++changed;
        } else if (dst[j] - acc > gate) {
            dst[j] = (dst[j] + acc) / 2;
            ++changed;
        }
    }

    return changed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_window_update(const int *src, int *dst, int n, int stride, int max_back, int gate)
{
    int changed = 0;

    if (src == 0 || dst == 0 || n <= 0 || stride <= 0 || max_back < 0) {
        return 0;
    }

    long long warmup_ll = (long long)max_back * (long long)stride;
    int warmup = warmup_ll >= (long long)n ? n : (int)warmup_ll;

    for (int j = 0; j < warmup; ++j) {
        int acc = 0;
        int w = 1;

        for (int k = 0; k <= max_back; ++k) {
            int idx = j - k * stride;
            if (idx < 0) {
                break;
            }

            int v = src[idx];
            if (v >= gate) {
                acc += v * w;
            } else {
                acc += v;
            }
            ++w;
        }

        if (acc > dst[j]) {
            dst[j] = acc;
            ++changed;
        } else if (dst[j] - acc > gate) {
            dst[j] = (dst[j] + acc) / 2;
            ++changed;
        }
    }

    for (int j = warmup; j < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));

        vint32m1_t vgate = __riscv_vmv_v_x_i32m1(gate, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

        for (int k = 0; k <= max_back; ++k) {
            int base = j - k * stride;
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(src + base), vl);

            vbool32_t m_lt = __riscv_vmslt_vv_i32m1_b32(v, vgate, vl);
            vbool32_t m_ge = __riscv_vmnot_m_b32(m_lt, vl);

            vint32m1_t vw = __riscv_vmul_vx_i32m1(v, k + 1, vl);
            vint32m1_t vsel = __riscv_vmerge_vvm_i32m1(v, vw, m_ge, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vsel, vl);
        }

        vint32m1_t vdst = __riscv_vle32_v_i32m1((const int32_t *)(dst + j), vl);
        vbool32_t m_gt = __riscv_vmslt_vv_i32m1_b32(vdst, vacc, vl);

        vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vdst, vacc, vl);
        vbool32_t m_diff = __riscv_vmslt_vv_i32m1_b32(vgate, vdiff, vl);
        vbool32_t m2 = __riscv_vmand_mm_b32(m_diff, __riscv_vmnot_m_b32(m_gt, vl), vl);

        vint32m1_t vnew = __riscv_vmerge_vvm_i32m1(vdst, vacc, m_gt, vl);

        vint32m1_t vsum = __riscv_vadd_vv_i32m1(vdst, vacc, vl);
        vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vsum, 1, vl);
        vbool32_t m_neg = __riscv_vmslt_vv_i32m1_b32(vsum, vzero, vl);
        vint32m1_t vlsb = __riscv_vand_vx_i32m1(vsum, 1, vl);
        vint32m1_t vadj = __riscv_vmerge_vvm_i32m1(vzero, vlsb, m_neg, vl);
        vint32m1_t vavg = __riscv_vadd_vv_i32m1(vhalf, vadj, vl);

        vnew = __riscv_vmerge_vvm_i32m1(vnew, vavg, m2, vl);
        __riscv_vse32_v_i32m1((int32_t *)(dst + j), vnew, vl);

        changed += (int)__riscv_vcpop_m_b32(m_gt, vl);
        changed += (int)__riscv_vcpop_m_b32(m2, vl);

        j += (int)vl;
    }

    return changed;
}
