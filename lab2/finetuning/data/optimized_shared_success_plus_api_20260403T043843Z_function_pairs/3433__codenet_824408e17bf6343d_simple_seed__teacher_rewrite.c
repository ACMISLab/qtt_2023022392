/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3433
 * Dataset record id: teacher::codenet_824408e17bf6343d_simple_seed::grounded_direct_v1
 * sample_id: codenet_824408e17bf6343d_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int accumulate_year_date(int year, int d_n, int d_unn, int *date_prefix) {
    int date = 0;
    for (int i1 = 1; i1 <= year; ++i1) {
        int add = (i1 % 3 == 0) ? d_unn : d_n;
        date += add;
        date_prefix[i1 - 1] = date;
    }
    return date;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_year_date(int year, int d_n, int d_unn, int *date_prefix)
{
    int date = 0;
    int i = 0;

    while (i < year) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(year - i));

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (unsigned int)(i + 1), vl);
        vuint32m1_t rem = __riscv_vremu_vx_u32m1(vidx, 3u, vl);
        vbool32_t m = __riscv_vmseq_vx_u32m1_b32(rem, 0u, vl);

        vint32m1_t adds = __riscv_vmv_v_x_i32m1((int32_t)d_n, vl);
        adds = __riscv_vadd_vx_i32m1_m(m, adds, (int32_t)(d_unn - d_n), vl);

        vint32m1_t pref = adds;
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        for (size_t shift = 1; shift < vl; shift <<= 1) {
            vint32m1_t slid = __riscv_vslideup_vx_i32m1(vzero, pref, shift, vl);
            pref = __riscv_vadd_vv_i32m1(pref, slid, vl);
        }

        vint32m1_t vout = __riscv_vadd_vx_i32m1(pref, date, vl);
        __riscv_vse32_v_i32m1(date_prefix + i, vout, vl);

        vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(vout, (size_t)(vl - 1), vl);
        date = __riscv_vmv_x_s_i32m1_i32(vlast);
        i += (int)vl;
    }

    return date;
}
