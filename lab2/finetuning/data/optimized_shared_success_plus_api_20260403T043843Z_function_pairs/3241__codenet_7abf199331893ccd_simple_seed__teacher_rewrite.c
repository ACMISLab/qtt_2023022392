/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3241
 * Dataset record id: teacher::codenet_7abf199331893ccd_simple_seed::grounded_direct_v1
 * sample_id: codenet_7abf199331893ccd_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: mat2d_int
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
int score_columns(const int *flag, const int *s, int rows, int cols)
{
    int total = 0;
    for (int c = 0; c < cols; ++c) {
        int same = 0;
        for (int r = 0; r < rows; ++r) {
            same += (flag[r] == *(s + r * cols + c));
        }
        total += (same > rows - same) ? same : (rows - same);
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int score_columns(const int *flag, const int *s, int rows, int cols)
{
    if (rows <= 0 || cols <= 0) return 0;

    size_t vl_sum = __riscv_vsetvl_e32m1((size_t)cols);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl_sum);

    for (int c = 0; c < cols; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
        vint32m1_t vsame = __riscv_vmv_v_x_i32m1(0, vl);

        for (int r = 0; r < rows; ++r) {
            int32_t fv = (int32_t)flag[r];
            const int32_t *rowp = (const int32_t *)(s + (size_t)r * (size_t)cols + (size_t)c);
            vint32m1_t vrow = __riscv_vle32_v_i32m1(rowp, vl);

            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vrow, fv, vl);
            vsame = __riscv_vadd_vx_i32m1_m(meq, vsame, 1, vl);
        }

        vint32m1_t vother = __riscv_vrsub_vx_i32m1(vsame, rows, vl);
        vint32m1_t vbest = __riscv_vmax_vv_i32m1(vsame, vother, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, vbest, vl);
        c += (int)vl;
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vinit, vl_sum);
    int32_t tmp[1];
    __riscv_vse32_v_i32m1(tmp, vred, 1);
    return (int)tmp[0];
}
