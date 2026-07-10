/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3657
 * Dataset record id: teacher::codenet_8c1cfae647712a70_variant_a::grounded_direct_v1
 * sample_id: codenet_8c1cfae647712a70_variant_a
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
int count_strided_target_quads(const int *x, int len, int stride, int target, int *segment_scores) {
    if (x == 0 || len <= 0 || stride <= 0) {
        return 0;
    }

    int total_hits = 0;
    int segment_id = 0;

    for (int base = 0; base < len; base += stride) {
        int hits = 0;
        int near_miss = 0;
        const int *anchor = x + base;

        for (int k = 0; k < 10; ++k) {
            int ik = base + k * stride;
            if (ik >= len) {
                break;
            }

            for (int l = 0; l < 10; ++l) {
                int il = base + l * stride;
                if (il >= len) {
                    break;
                }

                int pair_sum = x[ik] + x[il];

                for (int m = 0; m < 10; ++m) {
                    int im = base + m * stride;
                    if (im >= len) {
                        break;
                    }

                    int s = anchor[0] + pair_sum + x[im];
                    if (s == target) {
                        ++hits;
                    } else if (s < target && (target - s) <= 3) {
                        ++near_miss;
                    }
                }
            }
        }

        if (segment_scores != 0) {
            segment_scores[segment_id] = hits - near_miss;
        }
        total_hits += hits;
        ++segment_id;
    }

    return total_hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_target_quads(const int *x, int len, int stride, int target, int *segment_scores)
{
    if (x == 0 || len <= 0 || stride <= 0) {
        return 0;
    }

    int total_hits = 0;
    int segment_id = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int base = 0; base < len; base += stride) {
        int hits = 0;
        int near_miss = 0;
        const int *anchor = x + base;
        int anchor0 = anchor[0];

        int valid_count = (len - base + stride - 1) / stride;
        if (valid_count > 10) {
            valid_count = 10;
        }

        for (int k = 0; k < valid_count; ++k) {
            int xk = x[base + k * stride];
            for (int l = 0; l < valid_count; ++l) {
                int pair_sum = xk + x[base + l * stride];
                int bias = anchor0 + pair_sum;

                for (int m = 0; m < valid_count; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(valid_count - m));
                    const int32_t *src = (const int32_t *)(x + base + m * stride);
                    vint32m1_t vm = __riscv_vlse32_v_i32m1(src, byte_stride, vl);
                    vint32m1_t vs = __riscv_vadd_vx_i32m1(vm, bias, vl);
                    vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(vs, target, vl);
                    size_t eq_cnt = __riscv_vcpop_m_b32(m_eq, vl);
                    hits += (int)eq_cnt;

                    vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vs, target, vl);
                    vint32m1_t vdiff = __riscv_vrsub_vx_i32m1(vs, target, vl);
                    vbool32_t m_le3 = __riscv_vmsle_vx_i32m1_b32(vdiff, 3, vl);
                    vbool32_t m_near = __riscv_vmand_mm_b32(m_lt, m_le3, vl);
                    size_t near_cnt = __riscv_vcpop_m_b32(m_near, vl);
                    near_miss += (int)near_cnt;

                    m += (int)vl;
                }
            }
        }

        if (segment_scores != 0) {
            segment_scores[segment_id] = hits - near_miss;
        }
        total_hits += hits;
        ++segment_id;
    }

    return total_hits;
}
