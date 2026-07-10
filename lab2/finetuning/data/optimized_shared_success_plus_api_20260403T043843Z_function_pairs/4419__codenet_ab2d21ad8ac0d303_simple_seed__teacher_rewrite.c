/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4419
 * Dataset record id: teacher::codenet_ab2d21ad8ac0d303_simple_seed::grounded_direct_v1
 * sample_id: codenet_ab2d21ad8ac0d303_simple_seed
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
int initialize_column_starts(int H, int W, const char *c, unsigned char *visited, int *que, int *que_size) {
    int i, j;
    int q = 0;
    for (j = 0; j < W; ++j) {
        for (i = 0; i < H; ++i) {
            int idx = i * W + j;
            if (c[idx] == '@') {
                que[q++] = idx;
                visited[idx] = 1;
                break;
            }
        }
    }
    *que_size = q;
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int initialize_column_starts(int H, int W, const char *c, unsigned char *visited, int *que, int *que_size) {
    int q = 0;
    for (int j = 0; j < W; ++j) {
        int i = 0;
        while (i < H) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(H - i));
            const unsigned char *base =
                (const unsigned char *)(c + (ptrdiff_t)i * (ptrdiff_t)W + (ptrdiff_t)j);
            vuint8m1_t v = __riscv_vlse8_v_u8m1(base, (ptrdiff_t)W, vl);
            vbool8_t m = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'@', vl);
            long pos = __riscv_vfirst_m_b8(m, vl);
            if (pos >= 0) {
                int ii = i + (int)pos;
                int idx = ii * W + j;
                que[q++] = idx;
                visited[idx] = 1;
                break;
            }
            i += (int)vl;
        }
    }
    *que_size = q;
    return 1;
}
