/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4944
 * Dataset record id: teacher::codenet_c16432760148eb5b_simple_seed::grounded_direct_v1
 * sample_id: codenet_c16432760148eb5b_simple_seed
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
int improve_column_majority_score(const unsigned char *cells, int rows, int cols, int best_score) {
    int score = 0;
    for (int col = 0; col < cols; ++col) {
        int ones = 0;
        for (int row = 0; row < rows; ++row) {
            ones += cells[row * cols + col] != 0;
        }
        score += (ones > rows - ones) ? ones : (rows - ones);
    }
    return (score > best_score) ? score : best_score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int improve_column_majority_score(const unsigned char *cells, int rows, int cols, int best_score)
{
    int score = 0;

    if (rows > 0 && cols > 0) {
        const size_t stride = (size_t)cols;
        int col = 0;
        while (col < cols) {
            size_t remaining = (size_t)(cols - col);
            size_t vl = __riscv_vsetvl_e8m1(remaining);

            vuint32m4_t vonecnt = __riscv_vmv_v_x_u32m4(0, vl);

            const unsigned char *col_base = cells + col;
            for (int row = 0; row < rows; ++row) {
                const unsigned char *p = col_base + (size_t)row * stride;
                vuint8m1_t v = __riscv_vle8_v_u8m1(p, vl);
                vbool8_t nz = __riscv_vmsne_vx_u8m1_b8(v, 0, vl);
                vonecnt = __riscv_vadd_vx_u32m4_m(nz, vonecnt, 1, vl);
            }

            vuint32m4_t vzerocnt =
                __riscv_vrsub_vx_u32m4(vonecnt, (uint32_t)rows, vl);
            vuint32m4_t vmaj = __riscv_vmaxu_vv_u32m4(vonecnt, vzerocnt, vl);

            vuint32m1_t vinit = __riscv_vmv_v_x_u32m1(0, 1);
            vuint32m1_t vsum = __riscv_vredsum_vs_u32m4_u32m1(vmaj, vinit, vl);
            score += (int)__riscv_vmv_x_s_u32m1_u32(vsum);

            col += (int)vl;
        }
    }

    return (score > best_score) ? score : best_score;
}
