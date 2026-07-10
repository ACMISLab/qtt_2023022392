/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7141
 * Dataset record id: teacher::codenet_e680acd927dc1258_variant_b::grounded_direct_v1
 * sample_id: codenet_e680acd927dc1258_variant_b
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
void matrix_neighbor_accumulate(const float *src, float *dst, int rows, int cols, int z)
{
    if (!src || !dst || z < 0 || z == 10) {
        return;
    }
    if (rows < 3 || cols < 3) {
        return;
    }

    int row_begin = z;
    if (row_begin < 1) {
        row_begin = 1;
    }

    int row_end = row_begin + 10;
    if (row_end > rows - 1) {
        row_end = rows - 1;
    }

    for (int i = row_begin; i < row_end; ++i) {
        const float *up = src + (i - 1) * cols;
        const float *mid = src + i * cols;
        const float *down = src + (i + 1) * cols;
        float *out = dst + i * cols;

        for (int j = 1; j < cols - 1; ++j) {
            float acc = 0.0f;
            acc += up[j - 1] + up[j] + up[j + 1];
            acc += mid[j - 1] + mid[j] + mid[j + 1];
            acc += down[j - 1] + down[j] + down[j + 1];
            out[j] = acc;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_neighbor_accumulate(const float *src, float *dst, int rows, int cols, int z)
{
    if (!src || !dst || z < 0 || z == 10) {
        return;
    }
    if (rows < 3 || cols < 3) {
        return;
    }

    int row_begin = z;
    if (row_begin < 1) {
        row_begin = 1;
    }

    int row_end = row_begin + 10;
    if (row_end > rows - 1) {
        row_end = rows - 1;
    }

    for (int i = row_begin; i < row_end; ++i) {
        const float *up = src + (i - 1) * cols;
        const float *mid = src + i * cols;
        const float *down = src + (i + 1) * cols;
        float *out = dst + i * cols;

        for (int j = 1; j < cols - 1;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - j));

            vfloat32m1_t up_l = __riscv_vle32_v_f32m1(up + (j - 1), vl);
            vfloat32m1_t up_c = __riscv_vle32_v_f32m1(up + j, vl);
            vfloat32m1_t up_r = __riscv_vle32_v_f32m1(up + (j + 1), vl);

            vfloat32m1_t mid_l = __riscv_vle32_v_f32m1(mid + (j - 1), vl);
            vfloat32m1_t mid_c = __riscv_vle32_v_f32m1(mid + j, vl);
            vfloat32m1_t mid_r = __riscv_vle32_v_f32m1(mid + (j + 1), vl);

            vfloat32m1_t down_l = __riscv_vle32_v_f32m1(down + (j - 1), vl);
            vfloat32m1_t down_c = __riscv_vle32_v_f32m1(down + j, vl);
            vfloat32m1_t down_r = __riscv_vle32_v_f32m1(down + (j + 1), vl);

            vfloat32m1_t acc = __riscv_vfadd_vv_f32m1(up_l, up_c, vl);
            acc = __riscv_vfadd_vv_f32m1(acc, up_r, vl);

            vfloat32m1_t t = __riscv_vfadd_vv_f32m1(mid_l, mid_c, vl);
            t = __riscv_vfadd_vv_f32m1(t, mid_r, vl);
            acc = __riscv_vfadd_vv_f32m1(acc, t, vl);

            t = __riscv_vfadd_vv_f32m1(down_l, down_c, vl);
            t = __riscv_vfadd_vv_f32m1(t, down_r, vl);
            acc = __riscv_vfadd_vv_f32m1(acc, t, vl);

            __riscv_vse32_v_f32m1(out + j, acc, vl);
            j += (int)vl;
        }
    }
}
