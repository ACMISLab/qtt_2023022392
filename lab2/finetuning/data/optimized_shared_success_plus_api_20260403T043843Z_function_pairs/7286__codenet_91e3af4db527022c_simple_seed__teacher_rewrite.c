/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7286
 * Dataset record id: teacher::codenet_91e3af4db527022c_simple_seed::grounded_direct_v1
 * sample_id: codenet_91e3af4db527022c_simple_seed
 * split: test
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
void update_ans_simple(int cs, int h, int l, const int *bs, int *ans)
{
    if (cs <= h) {
        return;
    }
    int lsa = 0;
    int ls = 0;
    for (int k = 0; k < l * h; ++k) {
        int i = k / h + 1;
        int j = k % h + 1;
        if (bs[j * (l + 1) + i]) {
            ++ls;
        }
        if (j == h) {
            lsa += (ls > h - ls) ? ls : (h - ls);
            ls = 0;
        }
    }
    *ans = (lsa > *ans) ? lsa : *ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_ans_simple(int cs, int h, int l, const int *bs, int *ans)
{
    if (cs <= h) {
        return;
    }

    int lsa = 0;

    if (l > 0 && h > 0) {
        size_t vl = __riscv_vsetvlmax_e32m1();
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

        const int stride = l + 1;

        for (int i = 1; i <= l; i += (int)vl) {
            const uint32_t remaining = (uint32_t)(l - i + 1);
            vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vl);

            vint32m1_t vsum = vzero;
            const int32_t *rowp = (const int32_t *)(bs + stride + i);
            for (int j = 1; j <= h; ++j) {
                vint32m1_t vrow = __riscv_vle32_v_i32m1_m(m, rowp, vl);
                vsum = __riscv_vadd_vv_i32m1_m(m, vsum, vrow, vl);
                rowp += stride;
            }

            vint32m1_t vother = __riscv_vrsub_vx_i32m1(vsum, h, vl);
            vint32m1_t vmax = __riscv_vmax_vv_i32m1(vsum, vother, vl);
            vacc = __riscv_vadd_vv_i32m1_m(m, vacc, vmax, vl);
        }

        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
        lsa = __riscv_vmv_x_s_i32m1_i32(vred);
    }

    *ans = (lsa > *ans) ? lsa : *ans;
}
