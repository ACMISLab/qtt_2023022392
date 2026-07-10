/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4757
 * Dataset record id: teacher::codenet_b91fc121432f3158_simple_seed::grounded_direct_v1
 * sample_id: codenet_b91fc121432f3158_simple_seed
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
int bfs(int sy, int sx, int h, int w, unsigned char *used) {
    int i;
    int total = h * w;
    for (i = 0; i < total; ++i) {
        used[i] = 0;
    }
    if (sy >= 0 && sy < h && sx >= 0 && sx < w) {
        used[sy * w + sx] = 1;
        return 1;
    }
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs(int sy, int sx, int h, int w, unsigned char *used)
{
    int total = h * w;

    if (total > 0) {
        size_t n = (size_t)total;
        size_t off = 0;
        while (off < n) {
            size_t vl = __riscv_vsetvl_e8m8(n - off);
            vuint8m8_t vz = __riscv_vmv_v_x_u8m8(0, vl);
            __riscv_vse8_v_u8m8(used + off, vz, vl);
            off += vl;
        }
    }

    if (sy >= 0 && sy < h && sx >= 0 && sx < w) {
        used[sy * w + sx] = 1;
        return 1;
    }
    return 0;
}
