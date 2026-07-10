/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4607
 * Dataset record id: teacher::codenet_b26cef386a72938c_variant_a::grounded_direct_v1
 * sample_id: codenet_b26cef386a72938c_variant_a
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
int strided_overlap_score(const int *x, const int *y, int n, int m, int stride) {
    if (stride <= 0) {
        stride = 1;
    }

    int score = 0;
    for (int i = 0; i < n; i += stride) {
        int xi = x[i];
        int best_diff = 2147483647;

        for (int j = 0; j < m; ++j) {
            int diff = xi - y[j];
            if (diff < 0) {
                diff = -diff;
            }
            if (diff < best_diff) {
                best_diff = diff;
            }
            if (best_diff == 0) {
                break;
            }
        }

        if (best_diff == 0) {
            score += 2;
        } else if (best_diff <= stride) {
            score += 1;
        } else if (xi > 0) {
            score -= 1;
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_overlap_score(const int *x, const int *y, int n, int m, int stride)
{
    if (stride <= 0) {
        stride = 1;
    }

    int score = 0;
    for (int i = 0; i < n; i += stride) {
        int xi = x[i];
        int best_diff = 2147483647;

        if (m > 0) {
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)m);
            vint32m1_t vbest = __riscv_vmv_v_x_i32m1(best_diff, vlmax);

            for (int j = 0; j < m; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(m - j));
                vint32m1_t vy = __riscv_vle32_v_i32m1((const int32_t *)(y + j), vl);

                vint32m1_t vdiff = __riscv_vrsub_vx_i32m1(vy, xi, vl);
                vbool32_t vneg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
                vint32m1_t vnegdiff = __riscv_vneg_v_i32m1(vdiff, vl);
                vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vdiff, vnegdiff, vneg, vl);

                vbest = __riscv_vmin_vv_i32m1(vbest, vabs, vl);
                j += (int)vl;
            }

            vint32m1_t vinit = __riscv_vmv_v_x_i32m1(best_diff, vlmax);
            vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vbest, vinit, vlmax);
            best_diff = (int)__riscv_vmv_x_s_i32m1_i32(vred);
        }

        if (best_diff == 0) {
            score += 2;
        } else if (best_diff <= stride) {
            score += 1;
        } else if (xi > 0) {
            score -= 1;
        }
    }

    return score;
}
