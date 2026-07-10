/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0318
 * Dataset record id: teacher::codenet_02240115c367c3e9_variant_a::grounded_direct_v1
 * sample_id: codenet_02240115c367c3e9_variant_a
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
int count_strided_quad_matches(const int *a, int len, int stride, int target, int *per_head) {
    int total = 0;
    int i, j, k, l;

    if (!a || !per_head || len <= 0 || stride <= 0) {
        return 0;
    }

    for (i = 0; i < len; ++i) {
        per_head[i] = 0;
    }

    for (i = 0; i < len; ++i) {
        int ai = *(a + i * stride);
        int local = 0;

        for (j = 0; j < len; ++j) {
            int aij = ai + *(a + j * stride);

            for (k = 0; k < len; ++k) {
                int aijk = aij + *(a + k * stride);

                for (l = 0; l < len; ++l) {
                    int s = aijk + *(a + l * stride);
                    if (s == target) {
                        ++local;
                        if (((j + l) & 1) == 0) {
                            per_head[k] += 1;
                        }
                    }
                }
            }
        }

        per_head[i] += local;
        total += local;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_quad_matches(const int *a, int len, int stride, int target, int *per_head)
{
    int total = 0;

    if (!a || !per_head || len <= 0 || stride <= 0) {
        return 0;
    }

    for (int idx = 0; idx < len; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(len - idx));
        vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(per_head + idx, zeros, vl);
        idx += (int)vl;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < len; ++i) {
        int ai = *(a + i * stride);
        int local = 0;

        for (int j = 0; j < len; ++j) {
            int aij = ai + *(a + j * stride);
            const uint32_t j_parity = (uint32_t)(j & 1);

            for (int k = 0; k < len; ++k) {
                int aijk = aij + *(a + k * stride);

                for (int l = 0; l < len; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(len - l));
                    vint32m1_t vals = __riscv_vlse32_v_i32m1(a + l * stride, byte_stride, vl);
                    vint32m1_t sums = __riscv_vadd_vx_i32m1(vals, aijk, vl);
                    vbool32_t match = __riscv_vmseq_vx_i32m1_b32(sums, target, vl);
                    int hit_count = (int)__riscv_vcpop_m_b32(match, vl);
                    local += hit_count;

                    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                    vuint32m1_t idx = __riscv_vadd_vx_u32m1(vid, (uint32_t)l, vl);
                    vuint32m1_t parity = __riscv_vand_vx_u32m1(idx, 1u, vl);
                    vbool32_t parity_ok = __riscv_vmseq_vx_u32m1_b32(parity, j_parity, vl);
                    vbool32_t match_even = __riscv_vmand_mm_b32(match, parity_ok, vl);
                    per_head[k] += (int)__riscv_vcpop_m_b32(match_even, vl);

                    l += (int)vl;
                }
            }
        }

        per_head[i] += local;
        total += local;
    }

    return total;
}
