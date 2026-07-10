/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1886
 * Dataset record id: teacher::codenet_43ab6dd618077e63_variant_a::grounded_direct_v1
 * sample_id: codenet_43ab6dd618077e63_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int collect_strided_hotspots(const int *data, int n, int stride, int threshold,
                             int *indices, int *right_cache, int capacity,
                             long long *sum_out) {
    int left_count = 0;
    int right_count = 0;
    long long total = 0;
    int l, r;

    if (sum_out == 0) {
        return 0;
    }
    *sum_out = 0;
    if (data == 0 || n <= 0 || stride <= 0 || capacity < 0) {
        return 0;
    }
    if (capacity > 0 && (indices == 0 || right_cache == 0)) {
        return 0;
    }

    for (l = 0, r = n - 1; l <= r; l += stride, r -= stride) {
        int lv = *(data + l);
        if (lv >= threshold) {
            total += lv;
            if (left_count < capacity) {
                *(indices + left_count) = l;
                left_count++;
            }
        }

        if (l != r) {
            int rv = *(data + r);
            if (rv >= threshold) {
                total += rv;
                if (right_count < capacity) {
                    *(right_cache + right_count) = r;
                    right_count++;
                }
            }
        }
    }

    while (right_count > 0 && left_count < capacity) {
        right_count--;
        *(indices + left_count) = *(right_cache + right_count);
        left_count++;
    }

    *sum_out = total;
    return left_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_strided_hotspots(const int *data, int n, int stride, int threshold,
                             int *indices, int *right_cache, int capacity,
                             long long *sum_out)
{
    int left_count = 0;
    int right_count = 0;

    if (sum_out == 0) {
        return 0;
    }
    *sum_out = 0;
    if (data == 0 || n <= 0 || stride <= 0 || capacity < 0) {
        return 0;
    }
    if (capacity > 0 && (indices == 0 || right_cache == 0)) {
        return 0;
    }

    const int pairs = (n - 1) / (2 * stride) + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    ptrdiff_t neg_byte_stride = -byte_stride;

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0LL, vlmax);
    const vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0LL, vlmax);

    for (int k = 0; k < pairs; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(pairs - k));

        const int base_l = k * stride;
        const int base_r = (n - 1) - base_l;

        vint32m1_t v_l = __riscv_vlse32_v_i32m1(data + base_l, byte_stride, vl);
        vint32m1_t v_r = __riscv_vlse32_v_i32m1(data + base_r, neg_byte_stride, vl);

        vbool32_t m_l = __riscv_vmsge_vx_i32m1_b32(v_l, threshold, vl);

        vuint32m1_t v_id = __riscv_vid_v_u32m1(vl);
        vuint32m1_t v_off = __riscv_vmul_vx_u32m1(v_id, (uint32_t)stride, vl);
        vuint32m1_t v_l_idx = __riscv_vadd_vx_u32m1(v_off, (uint32_t)base_l, vl);
        vuint32m1_t v_n1 = __riscv_vmv_v_x_u32m1((uint32_t)(n - 1), vl);
        vuint32m1_t v_r_idx = __riscv_vsub_vv_u32m1(v_n1, v_l_idx, vl);

        vbool32_t m_pair = __riscv_vmsne_vv_u32m1_b32(v_l_idx, v_r_idx, vl);
        vbool32_t m_r = __riscv_vmsge_vx_i32m1_b32(v_r, threshold, vl);
        m_r = __riscv_vmand_mm_b32(m_r, m_pair, vl);

        if (capacity > 0) {
            int remain_l = capacity - left_count;
            if (remain_l > 0) {
                size_t cnt = __riscv_vcpop_m_b32(m_l, vl);
                if (cnt) {
                    if (cnt > (size_t)remain_l) {
                        cnt = (size_t)remain_l;
                    }
                    vuint32m1_t packed = __riscv_vcompress_vm_u32m1(v_l_idx, m_l, vl);
                    size_t svl = __riscv_vsetvl_e32m1(cnt);
                    __riscv_vse32_v_u32m1((uint32_t *)(indices + left_count), packed, svl);
                    left_count += (int)cnt;
                }
            }

            int remain_r = capacity - right_count;
            if (remain_r > 0) {
                size_t cnt = __riscv_vcpop_m_b32(m_r, vl);
                if (cnt) {
                    if (cnt > (size_t)remain_r) {
                        cnt = (size_t)remain_r;
                    }
                    vuint32m1_t packed = __riscv_vcompress_vm_u32m1(v_r_idx, m_r, vl);
                    size_t svl = __riscv_vsetvl_e32m1(cnt);
                    __riscv_vse32_v_u32m1((uint32_t *)(right_cache + right_count), packed, svl);
                    right_count += (int)cnt;
                }
            }
        }

        vint64m2_t v_l64 = __riscv_vsext_vf2_i64m2(v_l, vl);
        vint64m2_t v_r64 = __riscv_vsext_vf2_i64m2(v_r, vl);
        vint64m2_t v_l_masked = __riscv_vmerge_vvm_i64m2(vzero64, v_l64, m_l, vl);
        vint64m2_t v_r_masked = __riscv_vmerge_vvm_i64m2(vzero64, v_r64, m_r, vl);
        vsum = __riscv_vadd_vv_i64m2(vsum, v_l_masked, vl);
        vsum = __riscv_vadd_vv_i64m2(vsum, v_r_masked, vl);

        k += (int)vl;
    }

    vint64m1_t vred_init = __riscv_vmv_v_x_i64m1(0LL, vlmax);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum, vred_init, vlmax);
    long long total = __riscv_vmv_x_s_i64m1_i64(vred);

    while (right_count > 0 && left_count < capacity) {
        right_count--;
        indices[left_count] = right_cache[right_count];
        left_count++;
    }

    *sum_out = total;
    return left_count;
}
