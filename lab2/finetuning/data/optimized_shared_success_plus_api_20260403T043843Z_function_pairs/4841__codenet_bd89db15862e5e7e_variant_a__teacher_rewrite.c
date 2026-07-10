/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4841
 * Dataset record id: teacher::codenet_bd89db15862e5e7e_variant_a::grounded_direct_v1
 * sample_id: codenet_bd89db15862e5e7e_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int adjust_degree_penalties(const int *degree_table, int nV, int v, int w, int stride, int *penalty) {
    int odd_count = 0;
    int active_count = 0;
    long degree_sum = 0;

    if (nV <= 0 || stride <= 0 || degree_table == 0 || penalty == 0) {
        return 0;
    }

    for (int i = 0; i < nV; ++i) {
        int d = degree_table[i * stride];
        if (i == v || i == w) {
            continue;
        }

        degree_sum += d;
        active_count++;

        if ((d & 1) != 0) {
            penalty[i] += d + odd_count;
            odd_count++;
        } else if (penalty[i] > d) {
            penalty[i] -= d;
        } else if (penalty[i] > 0) {
            penalty[i]--;
        }
    }

    if (active_count > 0) {
        int mean = (int)(degree_sum / active_count);
        for (int i = 0; i < nV; ++i) {
            if (i == v || i == w) {
                continue;
            }
            if (penalty[i] < mean) {
                penalty[i] += (mean - penalty[i]) / 2;
            }
        }
    }

    return odd_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int adjust_degree_penalties(const int *degree_table, int nV, int v, int w, int stride, int *penalty)
{
    int odd_count = 0;
    int active_count = 0;
    long degree_sum = 0;

    if (nV <= 0 || stride <= 0 || degree_table == 0 || penalty == 0) {
        return 0;
    }

    const int *degp = degree_table;
    for (int i = 0; i < nV; ++i, degp += stride) {
        int d = *degp;
        if (i == v || i == w) {
            continue;
        }

        degree_sum += d;
        active_count++;

        int pen = penalty[i];
        if ((d & 1) != 0) {
            penalty[i] = pen + d + odd_count;
            odd_count++;
        } else if (pen > d) {
            penalty[i] = pen - d;
        } else if (pen > 0) {
            penalty[i] = pen - 1;
        }
    }

    if (active_count > 0) {
        int mean = (int)(degree_sum / active_count);

        int saved_v = 0;
        int saved_w = 0;
        int have_v = ((unsigned int)v < (unsigned int)nV);
        int have_w = ((unsigned int)w < (unsigned int)nV) && (w != v);
        if (have_v) {
            saved_v = penalty[v];
        }
        if (have_w) {
            saved_w = penalty[w];
        }

        for (int i = 0; i < nV; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(nV - i));
            vint32m1_t vpen = __riscv_vle32_v_i32m1(penalty + i, vl);
            vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vpen, mean, vl);

            vint32m1_t vmean = __riscv_vmv_v_x_i32m1(mean, vl);
            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vmean, vpen, vl);
            vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vdiff, 1, vl);
            vint32m1_t vnew = __riscv_vadd_vv_i32m1(vpen, vhalf, vl);
            vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vpen, vnew, m_lt, vl);

            __riscv_vse32_v_i32m1(penalty + i, vout, vl);
            i += (int)vl;
        }

        if (have_v) {
            penalty[v] = saved_v;
        }
        if (have_w) {
            penalty[w] = saved_w;
        }
    }

    return odd_count;
}
