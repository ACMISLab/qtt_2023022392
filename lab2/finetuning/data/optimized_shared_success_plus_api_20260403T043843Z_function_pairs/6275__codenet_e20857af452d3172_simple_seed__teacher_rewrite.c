/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6275
 * Dataset record id: teacher::codenet_e20857af452d3172_simple_seed::whitelist_strict_v1
 * sample_id: codenet_e20857af452d3172_simple_seed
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
void init_tim_grid(const char *map, int *tim, int h, int w, int stx, int sty)
{
    int inf = 1000000000;
    int total = h * w;
    for (int i = 0; i < total; ++i) {
        if (map[i] != 'X') {
            tim[i] = inf;
        }
    }
    tim[stx * w + sty] = 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_tim_grid(const char *map, int *tim, int h, int w, int stx, int sty) {
    const int32_t inf = 1000000000;
    const int total = h * w;

    int i = 0;
    while (i < total) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(total - i));

        vuint8m1_t vmap = __riscv_vle8_v_u8m1((const uint8_t *)(map + i), vl);
        vbool8_t m = __riscv_vmsne_vx_u8m1_b8(vmap, (uint8_t)'X', vl);

        vint32m4_t vinf = __riscv_vmv_v_x_i32m4(inf, vl);
        __riscv_vse32_v_i32m4_m(m, (int32_t *)(tim + i), vinf, vl);

        i += (int)vl;
    }

    tim[stx * w + sty] = 0;
}
