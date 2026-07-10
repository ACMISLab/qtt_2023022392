/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7155
 * Dataset record id: teacher::codenet_f7608279e8046c74_simple_seed::grounded_direct_v1
 * sample_id: codenet_f7608279e8046c74_simple_seed
 * split: val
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
int solve(int H, int W, const char *M, int *sx, int *sy) {
    int total = H * W;
    for (int i = 0; i < total; ++i) {
        if (M[i] == '@') {
            *sy = i / W + 1;
            *sx = i % W + 1;
            return 1;
        }
    }
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(int H, int W, const char *M, int *sx, int *sy)
{
    int total = H * W;
    int i = 0;
    while (i < total) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(total - i));
        vuint8m8_t v = __riscv_vle8_v_u8m8((const uint8_t *)(M + i), vl);
        vbool1_t m = __riscv_vmseq_vx_u8m8_b1(v, (uint8_t)'@', vl);
        long pos = __riscv_vfirst_m_b1(m, vl);
        if (pos >= 0) {
            int idx = i + (int)pos;
            *sy = idx / W + 1;
            *sx = idx % W + 1;
            return 1;
        }
        i += (int)vl;
    }

    return 0;
}
