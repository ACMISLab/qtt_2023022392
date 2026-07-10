/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3242
 * Dataset record id: teacher::codenet_7ac59e6dc9d4e0e0_variant_a::grounded_direct_v1
 * sample_id: codenet_7ac59e6dc9d4e0e0_variant_a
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
int strided_overlap_score(const int *a, const int *b, int n, int stride_a, int stride_b) {
    if (a == 0 || b == 0 || n <= 0) {
        return 0;
    }
    if (stride_a <= 0) {
        stride_a = 1;
    }
    if (stride_b <= 0) {
        stride_b = 1;
    }

    int score = 0;
    for (int i = 0; i < n; ++i) {
        int ai = *(a + i * stride_a);
        int found = 0;

        for (int j = 0; j < n; ++j) {
            if (j == i) {
                continue;
            }
            if (ai == *(b + j * stride_b)) {
                found = 1;
                break;
            }
        }

        if (found) {
            score += 1;
        } else if ((i % 2) == 0 && ai < 0) {
            score -= 1;
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_overlap_score(const int *a, const int *b, int n, int stride_a, int stride_b)
{
    if (a == 0 || b == 0 || n <= 0) {
        return 0;
    }
    if (stride_a <= 0) {
        stride_a = 1;
    }
    if (stride_b <= 0) {
        stride_b = 1;
    }

    int score = 0;
    ptrdiff_t byte_stride_b = (ptrdiff_t)stride_b * (ptrdiff_t)sizeof(int32_t);

    for (int i = 0; i < n; ++i) {
        int ai = *(a + i * stride_a);
        int found = 0;

        for (int j = 0; j < i; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(i - j));
            vint32m1_t vb = __riscv_vlse32_v_i32m1(
                (const int32_t *)(b + (ptrdiff_t)j * stride_b), byte_stride_b, vl);
            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vb, ai, vl);
            if (__riscv_vcpop_m_b32(m, vl)) {
                found = 1;
                break;
            }
            j += (int)vl;
        }

        for (int j = i + 1; !found && j < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
            vint32m1_t vb = __riscv_vlse32_v_i32m1(
                (const int32_t *)(b + (ptrdiff_t)j * stride_b), byte_stride_b, vl);
            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vb, ai, vl);
            if (__riscv_vcpop_m_b32(m, vl)) {
                found = 1;
                break;
            }
            j += (int)vl;
        }

        if (found) {
            score += 1;
        } else if (((i & 1) == 0) && ai < 0) {
            score -= 1;
        }
    }

    return score;
}
