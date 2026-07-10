/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5918
 * Dataset record id: teacher::codenet_fc127d18fd4e3841_simple_seed::grounded_direct_v1
 * sample_id: codenet_fc127d18fd4e3841_simple_seed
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
int enqueue_first_at_per_row(const char *c, int H, int W, unsigned char *visited, int *que) {
    int i, j;
    int tail = 0;
    for (i = 0; i < H; ++i) {
        for (j = 0; j < W; ++j) {
            int idx = i * W + j;
            if (c[idx] == '@') {
                que[tail++] = idx;
                visited[idx] = 1;
                break;
            }
        }
    }
    return tail;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int enqueue_first_at_per_row(const char *c, int H, int W, unsigned char *visited, int *que) {
    int tail = 0;
    if (H <= 0 || W <= 0) return 0;

    for (int i = 0; i < H; ++i) {
        int row_base = i * W;
        const uint8_t *row = (const uint8_t *)(c + row_base);

        int j = 0;
        while (j < W) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(W - j));
            vuint8m1_t v = __riscv_vle8_v_u8m1(row + j, vl);
            vbool8_t m = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'@', vl);
            long pos = __riscv_vfirst_m_b8(m, vl);
            if (pos >= 0) {
                int idx = row_base + j + (int)pos;
                que[tail++] = idx;
                visited[idx] = 1;
                break;
            }
            j += (int)vl;
        }
    }

    return tail;
}
