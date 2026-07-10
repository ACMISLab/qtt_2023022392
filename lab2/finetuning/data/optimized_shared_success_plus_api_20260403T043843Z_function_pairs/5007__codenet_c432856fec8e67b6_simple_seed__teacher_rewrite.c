/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5007
 * Dataset record id: teacher::codenet_c432856fec8e67b6_simple_seed::grounded_direct_v1
 * sample_id: codenet_c432856fec8e67b6_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_int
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
int move_w_and_clear(int *restrict map, int width, int *restrict pos_x, int pos_y, int p, int cnt) {
    for (int i = 1; i <= p; ++i) {
        int x = *pos_x - i;
        int idx = x * width + pos_y;
        int is_one = (map[idx] == 1);
        cnt -= is_one;
        map[idx] = is_one ? 0 : map[idx];
    }
    *pos_x -= p;
    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int move_w_and_clear(int *restrict map, int width, int *restrict pos_x, int pos_y, int p, int cnt)
{
    int start_pos_x = *pos_x;

    if (p > 0) {
        int x = start_pos_x - p;
        int remaining = p;
        long stride_bytes = (long)width * (long)sizeof(int32_t);
        int32_t *base = (int32_t *)(map + x * width + pos_y);

        size_t vlmax_used = 0;
        vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, __riscv_vsetvl_e32m1((size_t)1));

        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            vint32m1_t v = __riscv_vlse32_v_i32m1(base, stride_bytes, vl);
            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vone_mask = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);

            if (vlmax_used == 0) {
                vlmax_used = vl;
                vcount = vzero;
            }
            vcount = __riscv_vadd_vv_i32m1(vcount, vone_mask, vl);

            vint32m1_t vcleared = __riscv_vmerge_vxm_i32m1(v, 0, m, vl);
            __riscv_vsse32_v_i32m1(base, stride_bytes, vcleared, vl);

            base += (long)vl * (long)width;
            remaining -= (int)vl;
        }

        size_t vlr = __riscv_vsetvl_e32m1(vlmax_used);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlr);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vcount, vzero, vlr);
        cnt -= (int)__riscv_vmv_x_s_i32m1_i32(vsum);
    }

    *pos_x = start_pos_x - p;
    return cnt;
}
