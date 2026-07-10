/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6115
 * Dataset record id: teacher::codenet_73be3f77dfea43ad_simple_seed::whitelist_strict_v1
 * sample_id: codenet_73be3f77dfea43ad_simple_seed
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
void reset_queue_and_vis(int h, int w, unsigned char *vis, int start_x, int start_y, int *q_size) {
    while (*q_size > 0) {
        --(*q_size);
    }
    for (int i = 0; i < h * w; ++i) {
        vis[i] = 0;
    }
    vis[start_x * w + start_y] = 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void reset_queue_and_vis(int h, int w, unsigned char *vis, int start_x, int start_y, int *q_size)
{
    if (*q_size > 0) {
        *q_size = 0;
    }

    int total = h * w;
    if (total > 0) {
        unsigned char *p = vis;
        size_t remaining = (size_t)total;
        while (remaining) {
            size_t vl = __riscv_vsetvl_e8m8(remaining);
            vuint8m8_t z = __riscv_vmv_v_x_u8m8(0, vl);
            __riscv_vse8_v_u8m8(p, z, vl);
            p += vl;
            remaining -= vl;
        }
    }

    vis[start_x * w + start_y] = 1;
}
