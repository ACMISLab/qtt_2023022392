/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5251
 * Dataset record id: teacher::codenet_d0011eddffd681f0_simple_seed::grounded_direct_v1
 * sample_id: codenet_d0011eddffd681f0_simple_seed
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
int compute_target_distance_simple(const char *map, int *d, int h, int w, int target_y, int target_x) {
    int total = h * w;
    int value = 0;
    for (int i = 0; i < total; ++i) {
        if (map[i] == 'X') {
            d[i] = -1;
        } else {
            d[i] = value;
            value = value + 1;
        }
    }
    return d[target_y * w + target_x];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_target_distance_simple(const char *map, int *d, int h, int w, int target_y, int target_x)
{
    int total = h * w;
    int value = 0;

    int i = 0;
    while (i < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));

        vuint8m1_t vmap = __riscv_vle8_v_u8m1((const unsigned char *)map + (size_t)i, vl);
        vbool8_t m_x = __riscv_vmseq_vx_u8m1_b8(vmap, (unsigned char)'X', vl);
        size_t cnt_x = __riscv_vcpop_m_b8(m_x, vl);

        if (cnt_x == vl) {
            vint32m1_t vminus1 = __riscv_vmv_v_x_i32m1(-1, vl);
            __riscv_vse32_v_i32m1(d + i, vminus1, vl);
            i += (int)vl;
            continue;
        }

        if (cnt_x == 0) {
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vbase = __riscv_vmv_v_x_u32m1((unsigned int)value, vl);
            vuint32m1_t vout_u = __riscv_vadd_vv_u32m1(vbase, vid, vl);
            vint32m1_t vout = __riscv_vreinterpret_v_u32m1_i32m1(vout_u);
            __riscv_vse32_v_i32m1(d + i, vout, vl);
            value += (int)vl;
            i += (int)vl;
            continue;
        }

        for (size_t j = 0; j < vl; ++j) {
            int idx = i + (int)j;
            if (map[idx] == 'X') {
                d[idx] = -1;
            } else {
                d[idx] = value;
                value += 1;
            }
        }
        i += (int)vl;
    }

    return d[target_y * w + target_x];
}
