/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1820
 * Dataset record id: teacher::codenet_417ba1c67463b7dc_variant_a::grounded_direct_v1
 * sample_id: codenet_417ba1c67463b7dc_variant_a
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
int count_strided_bounded_triples(const int *arr, int n, int target, int stride, int *per_start) {
    if (!arr || !per_start || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        per_start[i] = 0;
    }

    if (n < 3) {
        return 0;
    }

    int total = 0;
    for (int i = 0; i < n - 2; ++i) {
        int local = 0;
        for (int j = i + 1; j < n - 1; ++j) {
            int base = arr[i] + arr[j];
            int near_miss = 0;
            for (int k = j + 1; k < n; k += stride) {
                int s = base + arr[k];
                if (s <= target) {
                    local += 1;
                } else if (!near_miss && s - target <= (arr[k] >= 0 ? arr[k] : -arr[k])) {
                    near_miss = 1;
                }
            }
            if (near_miss) {
                local += 1;
            }
        }
        per_start[i] = local;
        total += local;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_bounded_triples(const int *arr, int n, int target, int stride, int *per_start)
{
    if (!arr || !per_start || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        per_start[i] = 0;
    }

    if (n < 3) {
        return 0;
    }

    int total = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < n - 2; ++i) {
        int local = 0;
        for (int j = i + 1; j < n - 1; ++j) {
            int base = arr[i] + arr[j];
            int k0 = j + 1;
            int remaining = n - k0;
            int count = (remaining + stride - 1) / stride;

            if (count > 0) {
                size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
                vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vlmax);
                const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
                vbool32_t m_near_acc = __riscv_vmseq_vx_i32m1_b32(vzero, 1, vlmax);

                for (int p = 0; p < count; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(count - p));
                    const int32_t *kptr = (const int32_t *)(arr + k0 + p * stride);

                    const vint32m1_t vk = __riscv_vlse32_v_i32m1(kptr, byte_stride, vl);
                    const vint32m1_t vs = __riscv_vadd_vx_i32m1(vk, base, vl);

                    const vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(vs, target, vl);
                    vcnt = __riscv_vadd_vx_i32m1_m(m_le, vcnt, 1, vl);

                    const vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vs, target, vl);
                    const vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vs, target, vl);

                    const vint32m1_t vksign = __riscv_vsra_vx_i32m1(vk, 31, vl);
                    const vint32m1_t vkx = __riscv_vxor_vv_i32m1(vk, vksign, vl);
                    const vint32m1_t vkabs = __riscv_vsub_vv_i32m1(vkx, vksign, vl);

                    const vbool32_t m_diff = __riscv_vmsle_vv_i32m1_b32(vdiff, vkabs, vl);
                    const vbool32_t m_near = __riscv_vmand_mm_b32(m_gt, m_diff, vl);
                    m_near_acc = __riscv_vmor_mm_b32(m_near_acc, m_near, vl);

                    p += (int)vl;
                }

                const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero, vlmax);
                local += __riscv_vmv_x_s_i32m1_i32(vred);
                if (__riscv_vcpop_m_b32(m_near_acc, vlmax) != 0) {
                    local += 1;
                }
            }
        }
        per_start[i] = local;
        total += local;
    }

    return total;
}
