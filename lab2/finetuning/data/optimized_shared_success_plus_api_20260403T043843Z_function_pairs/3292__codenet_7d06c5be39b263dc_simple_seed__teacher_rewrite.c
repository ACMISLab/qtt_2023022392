/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3292
 * Dataset record id: teacher::codenet_7d06c5be39b263dc_simple_seed::grounded_direct_v1
 * sample_id: codenet_7d06c5be39b263dc_simple_seed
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
int jewel_map_is_empty(int height, int width, const unsigned char jewel_map[restrict static height][width]) {
    int is_empty = 1;
    for (int h = 0; h < height; ++h) {
        for (int w = 0; w < width; ++w) {
            is_empty &= (jewel_map[h][w] == 0);
        }
    }
    return is_empty;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int jewel_map_is_empty(int height, int width, const unsigned char jewel_map[restrict static height][width])
{
    if (height <= 0 || width <= 0) return 1;

    size_t total = (size_t)height * (size_t)width;
    const unsigned char *p = &jewel_map[0][0];

    size_t vlmax = __riscv_vsetvl_e8m1(~(size_t)0);
    vuint8m1_t vacc = __riscv_vmv_v_x_u8m1(0, vlmax);

    while (total >= vlmax) {
        vuint8m1_t v = __riscv_vle8_v_u8m1(p, vlmax);
        vacc = __riscv_vor_vv_u8m1(vacc, v, vlmax);
        p += vlmax;
        total -= vlmax;
    }

    vbool8_t mnz = __riscv_vmsne_vx_u8m1_b8(vacc, 0, vlmax);
    if (__riscv_vcpop_m_b8(mnz, vlmax) != 0) return 0;

    for (size_t i = 0; i < total; ++i) {
        if (p[i] != 0) return 0;
    }
    return 1;
}
