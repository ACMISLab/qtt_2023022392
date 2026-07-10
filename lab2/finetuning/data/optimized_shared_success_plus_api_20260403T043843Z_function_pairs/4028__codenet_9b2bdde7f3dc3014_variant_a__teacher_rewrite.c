/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4028
 * Dataset record id: teacher::codenet_9b2bdde7f3dc3014_variant_a::grounded_direct_v1
 * sample_id: codenet_9b2bdde7f3dc3014_variant_a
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
int count_bounded_quadruples_stride(const int *data, int n, int stride, int target, int *residual_hist, int hist_len) {
    if (data == 0 || residual_hist == 0 || n <= 0 || stride <= 0 || hist_len <= 0) {
        return 0;
    }

    for (int h = 0; h < hist_len; ++h) {
        residual_hist[h] = 0;
    }

    int total = 0;
    for (int i = 0; i < n; i += stride) {
        for (int j = i + stride; j < n; j += stride) {
            int pair_sum = *(data + i) + *(data + j);
            for (int k = j + stride; k < n; k += stride) {
                int triple_sum = pair_sum + *(data + k);
                for (int m = k + stride; m < n; m += stride) {
                    int sum = triple_sum + *(data + m);
                    if (sum <= target) {
                        int remain = target - sum;
                        if (remain < hist_len) {
                            residual_hist[remain] += 1;
                        }
                        total += 1;
                    }
                }
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_bounded_quadruples_stride(const int *data, int n, int stride, int target, int *residual_hist, int hist_len)
{
    if (data == 0 || residual_hist == 0 || n <= 0 || stride <= 0 || hist_len <= 0) {
        return 0;
    }

    for (int h = 0; h < hist_len; ++h) {
        residual_hist[h] = 0;
    }

    int total = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < n; i += stride) {
        for (int j = i + stride; j < n; j += stride) {
            int pair_sum = data[i] + data[j];
            for (int k = j + stride; k < n; k += stride) {
                int triple_sum = pair_sum + data[k];
                for (int m = k + stride; m < n; ) {
                    int avl = ((n - 1 - m) / stride) + 1;
                    size_t vl = __riscv_vsetvl_e32m1((size_t)avl);
                    vint32m1_t vm = __riscv_vlse32_v_i32m1((const int32_t *)(data + m), byte_stride, vl);
                    vint32m1_t vsum = __riscv_vadd_vx_i32m1(vm, triple_sum, vl);
                    vbool32_t m_total = __riscv_vmsle_vx_i32m1_b32(vsum, target, vl);
                    total += (int)__riscv_vcpop_m_b32(m_total, vl);

                    vint32m1_t vremain = __riscv_vadd_vx_i32m1(__riscv_vneg_v_i32m1(vsum, vl), target, vl);
                    vbool32_t m_hist = __riscv_vmslt_vx_i32m1_b32(vremain, hist_len, vl);
                    m_hist = __riscv_vmand_mm_b32(m_hist, m_total, vl);

                    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                    for (long idx = __riscv_vfirst_m_b32(m_hist, vl); idx >= 0;
                         idx = __riscv_vfirst_m_b32(m_hist, vl)) {
                        vint32m1_t rem_shift = __riscv_vslidedown_vx_i32m1(vremain, (size_t)idx, vl);
                        int remain = __riscv_vmv_x_s_i32m1_i32(rem_shift);
                        residual_hist[remain] += 1;

                        vbool32_t bit = __riscv_vmseq_vx_u32m1_b32(vid, (uint32_t)idx, vl);
                        m_hist = __riscv_vmandn_mm_b32(m_hist, bit, vl);
                    }

                    m += (int)vl * stride;
                }
            }
        }
    }

    return total;
}
