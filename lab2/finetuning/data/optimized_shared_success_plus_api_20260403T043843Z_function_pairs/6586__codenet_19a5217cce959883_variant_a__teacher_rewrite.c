/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6586
 * Dataset record id: teacher::codenet_19a5217cce959883_variant_a::typed_lane_retry_v1
 * sample_id: codenet_19a5217cce959883_variant_a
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
int count_strided_increasing_triplets(const int *values, int n, int stride, int max_sum, int *bucket, int bucket_count) {
    if (values == 0 || bucket == 0 || n <= 0 || stride <= 0 || bucket_count <= 0) {
        return 0;
    }

    for (int b = 0; b < bucket_count; ++b) {
        bucket[b] = 0;
    }

    int count = 0;
    for (int i = 0; i < n; i += stride) {
        int vi = values[i];
        for (int j = i + stride; j < n; j += stride) {
            int vj = values[j];
            if (vj <= vi) {
                continue;
            }

            int partial = vi + vj;
            if (partial > max_sum) {
                continue;
            }

            for (int k = j + stride; k < n; k += stride) {
                int vk = values[k];
                if (vk <= vj) {
                    continue;
                }

                int total = partial + vk;
                if (total <= max_sum) {
                    int idx = total % bucket_count;
                    if (idx < 0) {
                        idx += bucket_count;
                    }
                    bucket[idx] += 1;
                    count += 1;
                }
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_increasing_triplets(const int *values, int n, int stride, int max_sum, int *bucket, int bucket_count)
{
    if (values == 0 || bucket == 0 || n <= 0 || stride <= 0 || bucket_count <= 0) {
        return 0;
    }

    for (int b = 0; b < bucket_count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(bucket_count - b));
        vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(bucket + b, zeros, vl);
        b += (int)vl;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    int count = 0;
    const size_t vlmax = __riscv_vsetvlmax_e32m1();

    for (int i = 0; i < n; i += stride) {
        int vi = values[i];
        for (int j = i + stride; j < n; j += stride) {
            int vj = values[j];
            if (vj <= vi) {
                continue;
            }

            int partial = vi + vj;
            if (partial > max_sum) {
                continue;
            }

            vint32m1_t cnt_vec = __riscv_vmv_v_x_i32m1(0, vlmax);
            for (int k = j + stride; k < n; ) {
                int remaining = ((n - k - 1) / stride) + 1;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

                vint32m1_t vk_vec = __riscv_vlse32_v_i32m1(values + k, byte_stride, vl);
                vint32m1_t total_vec = __riscv_vadd_vx_i32m1(vk_vec, partial, vl);
                vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vk_vec, vj, vl);
                vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(total_vec, max_sum, vl);
                vbool32_t m_valid = __riscv_vmand_mm_b32(m_gt, m_le, vl);

                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, m_valid, vl);
                cnt_vec = __riscv_vadd_vv_i32m1(cnt_vec, vinc, vl);

                if (__riscv_vfirst_m_b32(m_valid, vl) >= 0) {
                    vint32m1_t idx_vec = __riscv_vrem_vx_i32m1(total_vec, bucket_count, vl);
                    vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(idx_vec, 0, vl);
                    idx_vec = __riscv_vadd_vx_i32m1_m(m_neg, idx_vec, bucket_count, vl);

                    vbool32_t active = m_valid;
                    while (1) {
                        if (__riscv_vfirst_m_b32(active, vl) < 0) {
                            break;
                        }

                        long pos = __riscv_vfirst_m_b32(active, vl);
                        vint32m1_t shifted = __riscv_vslidedown_vx_i32m1(idx_vec, (size_t)pos, vl);
                        int idx0 = __riscv_vmv_x_s_i32m1_i32(shifted);

                        vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(idx_vec, idx0, vl);
                        vbool32_t m_grp = __riscv_vmand_mm_b32(active, m_eq, vl);
                        size_t pop = __riscv_vcpop_m_b32(m_grp, vl);
                        bucket[idx0] += (int)pop;
                        active = __riscv_vmandn_mm_b32(active, m_grp, vl);
                    }
                }

                k += (int)vl * stride;
            }

            vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(cnt_vec, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
            count += __riscv_vmv_x_s_i32m1_i32(red);
        }
    }

    return count;
}
