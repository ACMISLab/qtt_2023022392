/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1392
 * Dataset record id: teacher::codenet_31bc4c3f0a915acf_simple_seed::grounded_direct_v1
 * sample_id: codenet_31bc4c3f0a915acf_simple_seed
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
int bfs(char c, const char *grid, int h, int w, int *d) {
    int n = h * w;
    int start = -1;
    for (int i = 0; i < n; ++i) {
        d[i] = 1000000000;
        if (grid[i] == c && start < 0) {
            start = i;
        }
    }
    if (start >= 0) {
        d[start] = 0;
    }
    return start;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs(char c, const char *grid, int h, int w, int *d)
{
    int n = h * w;
    int start = -1;

    int32_t *d32 = (int32_t *)d;
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vfill = __riscv_vmv_v_x_i32m1(1000000000, vl);
        __riscv_vse32_v_i32m1(d32 + i, vfill, vl);

        if (start < 0) {
            vuint8m1_t vg = __riscv_vle8_v_u8m1((const uint8_t *)(grid + i), vl);
            vbool8_t m = __riscv_vmseq_vx_u8m1_b8(vg, (uint8_t)c, vl);
            long pos = __riscv_vfirst_m_b8(m, vl);
            if (pos >= 0) {
                start = i + (int)pos;
            }
        }

        i += (int)vl;
    }

    if (start >= 0) {
        d[start] = 0;
    }
    return start;
}
