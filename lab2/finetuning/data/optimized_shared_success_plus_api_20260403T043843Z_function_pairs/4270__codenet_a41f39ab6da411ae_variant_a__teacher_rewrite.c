/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4270
 * Dataset record id: teacher::codenet_a41f39ab6da411ae_variant_a::grounded_direct_v1
 * sample_id: codenet_a41f39ab6da411ae_variant_a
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
int overlap_stride_reduce(const int *x, const int *y, int n, int step) {
    if (x == 0 || y == 0 || n <= 0) return 0;
    if (step <= 0) step = 1;

    int score = 0;
    int miss_streak = 0;

    for (int i = 0; i < n; i += step) {
        int xi = x[i];
        int found = 0;

        for (int j = 0; j < n; j += step) {
            if (xi == y[j]) {
                found = 1;
                break;
            }
        }

        if (found) {
            score += 2;
            if (i >= step && x[i - step] == xi) {
                score += 1;
            }
            miss_streak = 0;
        } else {
            score -= 1;
            miss_streak += 1;
            if (miss_streak >= 3) {
                score -= 2;
            }
        }
    }

    int variation = 0;
    for (int k = step; k < n; k += step) {
        int d = x[k] - x[k - step];
        variation += (d >= 0) ? d : -d;
    }

    if (variation > n) {
        score -= variation / (n + step);
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int overlap_stride_reduce(const int *x, const int *y, int n, int step) {
    if (x == 0 || y == 0 || n <= 0) return 0;
    if (step <= 0) step = 1;

    int score = 0;
    int miss_streak = 0;
    const int m = (n - 1) / step + 1;
    const ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);

    for (int t = 0; t < m; ++t) {
        int i = t * step;
        int xi = x[i];
        int found = 0;

        for (int j = 0; j < m; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(m - j));
            vint32m1_t vy = __riscv_vlse32_v_i32m1(y + (ptrdiff_t)j * step, byte_stride, vl);
            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vy, xi, vl);
            if (__riscv_vcpop_m_b32(meq, vl) != 0) {
                found = 1;
                break;
            }

            j += (int)vl;
        }

        if (found) {
            score += 2;
            if (i >= step && x[i - step] == xi) {
                score += 1;
            }
            miss_streak = 0;
        } else {
            score -= 1;
            miss_streak += 1;
            if (miss_streak >= 3) {
                score -= 2;
            }
        }
    }

    int variation = 0;
    if (m > 1) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)(m - 1));
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int t = 1; t < m; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(m - t));
            const int *curp = x + (ptrdiff_t)t * step;
            const int *prevp = x + (ptrdiff_t)(t - 1) * step;

            vint32m1_t vcur = __riscv_vlse32_v_i32m1(curp, byte_stride, vl);
            vint32m1_t vprev = __riscv_vlse32_v_i32m1(prevp, byte_stride, vl);
            vint32m1_t vd = __riscv_vsub_vv_i32m1(vcur, vprev, vl);
            vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vd, 0, vl);
            vint32m1_t vneg = __riscv_vneg_v_i32m1(vd, vl);
            vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vd, vneg, m_neg, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vabs, vl);

            t += (int)vl;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        __riscv_vse32_v_i32m1(&variation, vsum, 1);
    }

    if (variation > n) {
        score -= variation / (n + step);
    }

    return score;
}
