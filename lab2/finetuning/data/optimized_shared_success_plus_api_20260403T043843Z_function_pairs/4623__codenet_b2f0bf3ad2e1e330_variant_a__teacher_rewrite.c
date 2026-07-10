/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4623
 * Dataset record id: teacher::codenet_b2f0bf3ad2e1e330_variant_a::grounded_direct_v1
 * sample_id: codenet_b2f0bf3ad2e1e330_variant_a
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
int select_strided_minima_sum(const int *data, int n, int stride, int take, int *out_idx, int *out_val) {
    int i, j, t;
    int sum = 0;

    if (!data || !out_idx || !out_val || n <= 0 || stride <= 0 || take <= 0) {
        return 0;
    }

    if (take > n) {
        take = n;
    }

    for (i = 0; i < take; ++i) {
        int best_idx = -1;
        int best_val = 0;

        for (j = 0; j < n; ++j) {
            int used = 0;
            for (t = 0; t < i; ++t) {
                if (out_idx[t] == j) {
                    used = 1;
                    break;
                }
            }
            if (used) {
                continue;
            }

            {
                int v = data[j * stride];
                if (best_idx < 0 || v < best_val || (v == best_val && j < best_idx)) {
                    best_idx = j;
                    best_val = v;
                }
            }
        }

        out_idx[i] = best_idx;
        out_val[i] = best_val;
        sum += best_val;
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int select_strided_minima_sum(const int *data, int n, int stride, int take, int *out_idx, int *out_val)
{
    int i, j, t;
    int sum = 0;

    if (!data || !out_idx || !out_val || n <= 0 || stride <= 0 || take <= 0) {
        return 0;
    }

    if (take > n) {
        take = n;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (i = 0; i < take; ++i) {
        int best_idx = -1;
        int best_val = 0;

        for (j = 0; j < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
            const int *base = data + (ptrdiff_t)j * (ptrdiff_t)stride;
            vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)base, byte_stride, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t idxv = __riscv_vadd_vx_u32m1(vid, (uint32_t)j, vl);

            vbool32_t unused = __riscv_vmseq_vv_u32m1_b32(idxv, idxv, vl);
            for (t = 0; t < i; ++t) {
                vbool32_t ne = __riscv_vmsne_vx_u32m1_b32(idxv, (uint32_t)out_idx[t], vl);
                unused = __riscv_vmand_mm_b32(unused, ne, vl);
            }

            long first_unused = __riscv_vfirst_m_b32(unused, vl);
            if (first_unused >= 0) {
                vint32m1_t init = __riscv_vmv_v_x_i32m1(2147483647, vl);
                vint32m1_t vmin1 = __riscv_vredmin_vs_i32m1_i32m1_m(unused, v, init, vl);
                int32_t min_buf[1];
                __riscv_vse32_v_i32m1(min_buf, vmin1, 1);
                int min_val = (int)min_buf[0];

                vbool32_t is_min = __riscv_vmseq_vx_i32m1_b32(v, min_val, vl);
                vbool32_t best_mask = __riscv_vmand_mm_b32(is_min, unused, vl);
                long pos = __riscv_vfirst_m_b32(best_mask, vl);
                if (pos >= 0) {
                    int idx = j + (int)pos;
                    if (best_idx < 0 || min_val < best_val || (min_val == best_val && idx < best_idx)) {
                        best_idx = idx;
                        best_val = min_val;
                    }
                }
            }

            j += (int)vl;
        }

        out_idx[i] = best_idx;
        out_val[i] = best_val;
        sum += best_val;
    }

    return sum;
}
