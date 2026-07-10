/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5711
 * Dataset record id: teacher::codenet_e96ebc1fa3fb4df4_simple_seed::grounded_direct_v1
 * sample_id: codenet_e96ebc1fa3fb4df4_simple_seed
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
int solve(int h, int w, const char m[h][w]) {
    int bx = -1, by = -1;
    for (int i = 0; i < h; ++i) {
        for (int j = 0; j < w; ++j) {
            if (m[i][j] == 'S') {
                bx = i;
                by = j;
                break;
            }
        }
        if (bx != -1) {
            break;
        }
    }
    int ans = 0;
    if (bx != -1) {
        ans = bx * w + by;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(int h, int w, const char m[h][w]) {
    if (h <= 0 || w <= 0) {
        return 0;
    }

    for (int i = 0; i < h; ++i) {
        const unsigned char *row = (const unsigned char *)(const void *)m[i];
        int j = 0;
        while (j < w) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(w - j));
            vuint8m1_t v = __riscv_vle8_v_u8m1(row + j, vl);
            vbool8_t mS = __riscv_vmseq_vx_u8m1_b8(v, (unsigned char)'S', vl);
            long idx = __riscv_vfirst_m_b8(mS, vl);
            if (idx >= 0) {
                return i * w + (j + (int)idx);
            }
            j += (int)vl;
        }
    }
    return 0;
}
