/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7017
 * Dataset record id: teacher::codenet_aca468e4d986a282_variant_a::grounded_direct_v1
 * sample_id: codenet_aca468e4d986a282_variant_a
 * split: val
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
int displaced_overlap_score(const int *a, const int *b, int n, int stride) {
    if (a == 0 || b == 0 || n <= 0 || stride <= 0) return 0;

    int score = 0;
    for (int i = 0; i < n; i += stride) {
        int ai = *(a + i);
        int local = 0;

        if (ai == *(b + i)) {
            local = 3;
        } else {
            for (int j = 0; j < n; j += stride) {
                if (j == i) continue;

                int bj = *(b + j);
                if (ai == bj) {
                    local = 2;
                    break;
                }

                int diff = ai - bj;
                if (diff < 0) diff = -diff;
                if (diff == 1 && local == 0) {
                    local = 1;
                }
            }
        }

        score += local;
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int displaced_overlap_score(const int *a, const int *b, int n, int stride)
{
    if (a == 0 || b == 0 || n <= 0 || stride <= 0) return 0;

    int score = 0;
    int count = (n + stride - 1) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int k = 0; k < count; ++k) {
        int i = k * stride;
        int ai = a[i];
        int bi = b[i];
        if (ai == bi) {
            score += 3;
            continue;
        }

        int found_exact = 0;
        for (int k2 = 0; k2 < count; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k2));
            vint32m1_t vb = __riscv_vlse32_v_i32m1((const int32_t *)(b + k2 * stride), byte_stride, vl);
            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vb, ai, vl);
            if (__riscv_vcpop_m_b32(meq, vl) != 0) {
                found_exact = 1;
                break;
            }
            k2 += (int)vl;
        }

        if (found_exact) {
            score += 2;
            continue;
        }

        int found_diff1 = 0;
        for (int k2 = 0; k2 < k; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(k - k2));
            vint32m1_t vb = __riscv_vlse32_v_i32m1((const int32_t *)(b + k2 * stride), byte_stride, vl);
            vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vb, ai, vl);
            vbool32_t mpos = __riscv_vmseq_vx_i32m1_b32(vdiff, 1, vl);
            vbool32_t mneg = __riscv_vmseq_vx_i32m1_b32(vdiff, -1, vl);
            if (__riscv_vcpop_m_b32(mpos, vl) != 0 || __riscv_vcpop_m_b32(mneg, vl) != 0) {
                found_diff1 = 1;
                break;
            }
            k2 += (int)vl;
        }
        for (int k2 = k + 1; k2 < count && !found_diff1; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k2));
            vint32m1_t vb = __riscv_vlse32_v_i32m1((const int32_t *)(b + k2 * stride), byte_stride, vl);
            vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vb, ai, vl);
            vbool32_t mpos = __riscv_vmseq_vx_i32m1_b32(vdiff, 1, vl);
            vbool32_t mneg = __riscv_vmseq_vx_i32m1_b32(vdiff, -1, vl);
            if (__riscv_vcpop_m_b32(mpos, vl) != 0 || __riscv_vcpop_m_b32(mneg, vl) != 0) {
                found_diff1 = 1;
                break;
            }
            k2 += (int)vl;
        }

        score += found_diff1;
    }

    return score;
}
