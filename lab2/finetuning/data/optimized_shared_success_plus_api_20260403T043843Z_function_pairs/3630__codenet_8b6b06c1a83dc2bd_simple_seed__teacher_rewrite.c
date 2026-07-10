/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3630
 * Dataset record id: teacher::codenet_8b6b06c1a83dc2bd_simple_seed::grounded_direct_v1
 * sample_id: codenet_8b6b06c1a83dc2bd_simple_seed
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
int simple_path_steps(const char *grid, int rows, int cols, int s, int g) {
    int pos = s;
    int steps = 0;
    int total = rows * cols;
    while (pos != g && pos >= 0 && pos < total) {
        if (grid[pos] == 'X') {
            return -1;
        }
        pos += (pos < g) ? 1 : -1;
        ++steps;
    }
    return (pos == g) ? steps : -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_path_steps(const char *grid, int rows, int cols, int s, int g)
{
    int pos = s;
    int total = rows * cols;

    if (pos == g) {
        return 0;
    }
    if (pos < 0 || pos >= total) {
        return -1;
    }
    if (g < 0 || g >= total) {
        return -1;
    }

    int start, len;
    if (pos < g) {
        start = pos;
        len = g - pos;
    } else {
        start = g + 1;
        len = pos - g;
    }

    const int8_t *p = (const int8_t *)grid + start;
    size_t remaining = (size_t)len;
    while (remaining) {
        size_t vl = __riscv_vsetvl_e8m1(remaining);
        vint8m1_t v = __riscv_vle8_v_i8m1(p, vl);
        vbool8_t m = __riscv_vmseq_vx_i8m1_b8(v, (int8_t)'X', vl);
        long first = __riscv_vfirst_m_b8(m, vl);
        if (first >= 0) {
            return -1;
        }
        p += vl;
        remaining -= vl;
    }

    return len;
}
