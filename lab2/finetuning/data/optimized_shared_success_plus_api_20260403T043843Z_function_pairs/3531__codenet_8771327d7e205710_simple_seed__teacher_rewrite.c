/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3531
 * Dataset record id: teacher::codenet_8771327d7e205710_simple_seed::grounded_direct_v1
 * sample_id: codenet_8771327d7e205710_simple_seed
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
int find_target_index(const char *grid, int rows, int cols, char target) {
    int i = 0;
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
int find_target_index(const char *grid, int rows, int cols, char target)
{
    int total = rows * cols;
    if (total <= 0) {
        return -1;
    }

    const unsigned char *p = (const unsigned char *)grid;
    const unsigned char t = (unsigned char)target;
    size_t n = (size_t)total;

    size_t i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e8m8(n - i);
        vuint8m8_t v = __riscv_vle8_v_u8m8(p + i, vl);
        vbool1_t m = __riscv_vmseq_vx_u8m8_b1(v, t, vl);
        long pos = __riscv_vfirst_m_b1(m, vl);
        if (pos >= 0) {
            return (int)(i + (size_t)pos);
        }
        i += vl;
    }

    return -1;
}
