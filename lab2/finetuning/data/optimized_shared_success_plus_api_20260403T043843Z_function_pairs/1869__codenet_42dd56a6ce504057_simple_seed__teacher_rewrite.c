/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1869
 * Dataset record id: teacher::codenet_42dd56a6ce504057_simple_seed::grounded_direct_v1
 * sample_id: codenet_42dd56a6ce504057_simple_seed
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
int find_digit_linear(const char *grid, int rows, int cols, int k) {
    int i = 0;
    char target = (char)('0' + k);
    int total = rows * cols;
    while (i < total) {
        if (grid[i] == target) {
            return i;
        }
        i++;
    }
    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_digit_linear(const char *grid, int rows, int cols, int k)
{
    char target = (char)('0' + k);
    int total = rows * cols;
    int i = 0;

    while (i < total) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(total - i));
        vint8m1_t v = __riscv_vle8_v_i8m1((const int8_t *)(grid + i), vl);
        vbool8_t m = __riscv_vmseq_vx_i8m1_b8(v, (int8_t)target, vl);
        long pos = __riscv_vfirst_m_b8(m, vl);
        if (pos >= 0) {
            return i + (int)pos;
        }
        i += (int)vl;
    }

    return -1;
}
