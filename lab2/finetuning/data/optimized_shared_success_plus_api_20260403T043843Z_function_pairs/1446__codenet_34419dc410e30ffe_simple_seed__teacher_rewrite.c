/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1446
 * Dataset record id: teacher::codenet_34419dc410e30ffe_simple_seed::grounded_direct_v1
 * sample_id: codenet_34419dc410e30ffe_simple_seed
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
int column_vote_score(const int *r, const int *a, int rows, int cols)
{
    int total = 0;
    for (int j = 0; j < cols; ++j) {
        int num = 0;
        for (int i = 0; i < rows; ++i) {
            int v = a[i * cols + j];
            num += (r[i] * (2 * v - 1) == 1);
        }
        total += (num > rows / 2) ? num : (rows - num);
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int column_vote_score(const int *r, const int *a, int rows, int cols)
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int total = 0;
    int half = rows / 2;

    for (int j = 0; j < cols;) {
        unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(cols - j));

        vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vl);

        for (int i = 0; i < rows; ++i) {
            const int *rowp = a + (unsigned long)i * (unsigned long)cols + (unsigned long)j;
            vint32m1_t vv = __riscv_vle32_v_i32m1(rowp, vl);

            vint32m1_t v2 = __riscv_vmul_vx_i32m1(vv, 2, vl);
            vint32m1_t v2m1 = __riscv_vadd_vx_i32m1(v2, -1, vl);
            vint32m1_t vp = __riscv_vmul_vx_i32m1(v2m1, r[i], vl);

            vbool32_t mask_match = __riscv_vmseq_vx_i32m1_b32(vp, 1, vl);
            vcount = __riscv_vadd_vx_i32m1_m(mask_match, vcount, 1, vl);
        }

        vint32m1_t vother = __riscv_vrsub_vx_i32m1(vcount, rows, vl);
        vbool32_t mask_gt = __riscv_vmsgt_vx_i32m1_b32(vcount, half, vl);

        vint32m1_t vsel = vother;
        vint32m1_t delta = __riscv_vsub_vv_i32m1(vcount, vother, vl);
        vsel = __riscv_vadd_vv_i32m1_m(mask_gt, vsel, delta, vl);

        vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vsel, vinit, vl);
        total += __riscv_vmv_x_s_i32m1_i32(vsum);

        j += (int)vl;
    }

    return total;
}
