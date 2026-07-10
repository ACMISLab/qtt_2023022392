/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5269
 * Dataset record id: teacher::codenet_d1894b85bd8bd970_variant_a::grounded_direct_v1
 * sample_id: codenet_d1894b85bd8bd970_variant_a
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
int accumulate_stride_conflict_score(const int *arr, int n, int stride, int bonus) {
    if (!arr || n <= 0 || stride <= 0) {
        return 0;
    }

    int score = 0;
    for (int i = 0; i < n; i += stride) {
        int value = *(arr + i);
        int conflict = 0;

        for (int j = i + stride; j < n; j += stride) {
            if (value == *(arr + j)) {
                conflict = 1;
                break;
            }
        }

        if (conflict) {
            score += (value >= 0) ? (value + bonus) : (bonus - value);
        } else if (((i / stride) & 1) == 0) {
            score += value;
        } else {
            score -= value;
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_stride_conflict_score(const int *arr, int n, int stride, int bonus)
{
    if (!arr || n <= 0 || stride <= 0) {
        return 0;
    }

    int score = 0;
    int step_index = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < n; i += stride, ++step_index) {
        int value = *(arr + i);
        int conflict = 0;

        int j = i + stride;
        while (j < n) {
            int remaining = (n - j + stride - 1) / stride;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t vchunk = __riscv_vlse32_v_i32m1(arr + j, byte_stride, vl);
            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vchunk, value, vl);
            if (__riscv_vfirst_m_b32(meq, vl) >= 0) {
                conflict = 1;
                break;
            }

            j += (int)(vl * (size_t)stride);
        }

        if (conflict) {
            score += (value >= 0) ? (value + bonus) : (bonus - value);
        } else if ((step_index & 1) == 0) {
            score += value;
        } else {
            score -= value;
        }
    }

    return score;
}
