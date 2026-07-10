/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3928
 * Dataset record id: teacher::codenet_961f0757915c59fc_variant_b::grounded_direct_v1
 * sample_id: codenet_961f0757915c59fc_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: mat2d_fp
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
int matrix_mid_split_accumulate(const float *src, float *dst, int rows, int cols, int stride)
{
    if (src == 0 || dst == 0 || rows < 3 || cols < 3 || stride < cols) {
        return -1;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            dst[r * stride + c] = 0.0f;
            c++;
        }
        r++;
    }

    int slow = 1;
    int fast = 1;
    while (fast + 2 < cols - 1) {
        slow += 1;
        fast += 2;
    }

    int interior = cols - 2;
    int split = slow;
    if (interior % 2 == 0) {
        split += 1;
    }
    if (split > cols - 2) {
        split = cols - 2;
    }

    r = 1;
    while (r < rows - 1) {
        const float *top = src + (r - 1) * stride;
        const float *mid = src + r * stride;
        const float *bot = src + (r + 1) * stride;
        float *out = dst + r * stride;

        int c = 1;
        while (c <= split) {
            out[c] = top[c - 1] + top[c] + top[c + 1]
                   + mid[c - 1] + mid[c] + mid[c + 1]
                   + bot[c - 1] + bot[c] + bot[c + 1];
            c++;
        }

        while (c < cols - 1) {
            out[c] = top[c] + mid[c - 1] + mid[c] + mid[c + 1] + bot[c];
            c++;
        }

        r++;
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int matrix_mid_split_accumulate(const float *src, float *dst, int rows, int cols, int stride)
{
    if (src == 0 || dst == 0 || rows < 3 || cols < 3 || stride < cols) {
        return -1;
    }

    for (int r = 0; r < rows; r++) {
        float *row = dst + r * stride;
        int remaining = cols;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vfloat32m1_t z = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            __riscv_vse32_v_f32m1(row, z, vl);
            row += (int)vl;
            remaining -= (int)vl;
        }
    }

    int slow = 1;
    int fast = 1;
    while (fast + 2 < cols - 1) {
        slow += 1;
        fast += 2;
    }

    int interior = cols - 2;
    int split = slow;
    if (interior % 2 == 0) {
        split += 1;
    }
    if (split > cols - 2) {
        split = cols - 2;
    }

    for (int r = 1; r < rows - 1; r++) {
        const float *top = src + (r - 1) * stride;
        const float *mid = src + r * stride;
        const float *bot = src + (r + 1) * stride;
        float *out = dst + r * stride;

        int c = 1;
        while (c <= split) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(split - c + 1));

            vfloat32m1_t t0 = __riscv_vle32_v_f32m1(top + c - 1, vl);
            vfloat32m1_t t1 = __riscv_vle32_v_f32m1(top + c, vl);
            vfloat32m1_t t2 = __riscv_vle32_v_f32m1(top + c + 1, vl);
            vfloat32m1_t m0 = __riscv_vle32_v_f32m1(mid + c - 1, vl);
            vfloat32m1_t m1 = __riscv_vle32_v_f32m1(mid + c, vl);
            vfloat32m1_t m2 = __riscv_vle32_v_f32m1(mid + c + 1, vl);
            vfloat32m1_t b0 = __riscv_vle32_v_f32m1(bot + c - 1, vl);
            vfloat32m1_t b1 = __riscv_vle32_v_f32m1(bot + c, vl);
            vfloat32m1_t b2 = __riscv_vle32_v_f32m1(bot + c + 1, vl);

            vfloat32m1_t s = __riscv_vfadd_vv_f32m1(t0, t1, vl);
            s = __riscv_vfadd_vv_f32m1(s, t2, vl);
            s = __riscv_vfadd_vv_f32m1(s, m0, vl);
            s = __riscv_vfadd_vv_f32m1(s, m1, vl);
            s = __riscv_vfadd_vv_f32m1(s, m2, vl);
            s = __riscv_vfadd_vv_f32m1(s, b0, vl);
            s = __riscv_vfadd_vv_f32m1(s, b1, vl);
            s = __riscv_vfadd_vv_f32m1(s, b2, vl);

            __riscv_vse32_v_f32m1(out + c, s, vl);
            c += (int)vl;
        }

        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vfloat32m1_t t = __riscv_vle32_v_f32m1(top + c, vl);
            vfloat32m1_t ml = __riscv_vle32_v_f32m1(mid + c - 1, vl);
            vfloat32m1_t mm = __riscv_vle32_v_f32m1(mid + c, vl);
            vfloat32m1_t mr = __riscv_vle32_v_f32m1(mid + c + 1, vl);
            vfloat32m1_t b = __riscv_vle32_v_f32m1(bot + c, vl);

            vfloat32m1_t s = __riscv_vfadd_vv_f32m1(t, ml, vl);
            s = __riscv_vfadd_vv_f32m1(s, mm, vl);
            s = __riscv_vfadd_vv_f32m1(s, mr, vl);
            s = __riscv_vfadd_vv_f32m1(s, b, vl);

            __riscv_vse32_v_f32m1(out + c, s, vl);
            c += (int)vl;
        }
    }

    return 0;
}
