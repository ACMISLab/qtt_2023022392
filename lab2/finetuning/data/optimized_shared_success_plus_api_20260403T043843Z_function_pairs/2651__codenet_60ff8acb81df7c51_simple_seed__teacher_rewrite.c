/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2651
 * Dataset record id: teacher::codenet_60ff8acb81df7c51_simple_seed::grounded_direct_v1
 * sample_id: codenet_60ff8acb81df7c51_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int clear_delnum_region(int rows, int cols, int *restrict map, int index, int delnum) {
    int score = 0;
    if (rows <= 0 || cols <= 0 || index >= cols) return 0;
    if (index < 0) index = 0;

    for (int i = 0; i < rows; ++i) {
        int base = i * cols;
        int end = index - 1;

        for (int j = index; j < cols; ++j) {
            int hit = (map[base + j] == delnum);
            end = hit ? j : end;
        }

        int stop = end + 1;
        stop = (stop < cols) ? stop : (cols - 1);

        for (int j = index; j <= stop; ++j) {
            int v = map[base + j];
            int hit = (v == delnum);
            map[base + j] = hit ? 0 : v;
            score += hit ? delnum : 0;
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int clear_delnum_region(int rows, int cols, int *restrict map, int index, int delnum)
{
    int score = 0;
    if (rows <= 0 || cols <= 0 || index >= cols) return 0;
    if (index < 0) index = 0;

    for (int i = 0; i < rows; ++i) {
        int base = i * cols;
        int end = index - 1;

        for (int j = index; j < cols; ++j) {
            if (map[base + j] == delnum) {
                end = j;
            }
        }

        int stop = end + 1;
        stop = (stop < cols) ? stop : (cols - 1);

        int len = stop - index + 1;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)len);
        vint32m1_t hits_v = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int j = index; j <= stop; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(stop - j + 1));
            int *ptr = map + base + j;
            vint32m1_t v = __riscv_vle32_v_i32m1(ptr, vl);
            vbool32_t hit = __riscv_vmseq_vx_i32m1_b32(v, delnum, vl);

            vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
            hits_v = __riscv_vadd_vv_i32m1_m(hit, hits_v, ones, vl);

            vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1_m(hit, ptr, zero, vl);
            j += (int)vl;
        }

        __riscv_vsetvl_e32m1(vlmax);
        vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(hits_v, z, vlmax);
        int hits = __riscv_vmv_x_s_i32m1_i32(red);
        score += hits * delnum;
    }

    return score;
}
