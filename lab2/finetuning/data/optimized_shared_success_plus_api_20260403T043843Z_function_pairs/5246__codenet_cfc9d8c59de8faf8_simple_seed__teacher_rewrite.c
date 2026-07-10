/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5246
 * Dataset record id: teacher::codenet_cfc9d8c59de8faf8_simple_seed::grounded_direct_v1
 * sample_id: codenet_cfc9d8c59de8faf8_simple_seed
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
char *subtract_decimal_strings(const char *restrict a, const char *restrict b, char *restrict ans, int dc) {
    int down = 0;
    for (int i = dc - 1; i >= 0; --i) {
        int t = a[i] - b[i] - down;
        int borrow = (t < 0);
        ans[i] = (char)(t + (borrow ? 10 : 0) + '0');
        down = borrow;
    }
    ans[dc] = '\0';
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char * subtract_decimal_strings(const char *restrict a, const char *restrict b, char *restrict ans, int dc)
{
    int down = 0;

    int i = dc;
    while (i > 0) {
        int chunk = i < 64 ? i : 64;
        size_t vl = __riscv_vsetvl_e8m1((size_t)chunk);

        const unsigned char *ap = (const unsigned char *)a + (ptrdiff_t)(i - 1);
        const unsigned char *bp = (const unsigned char *)b + (ptrdiff_t)(i - 1);
        unsigned char *op = (unsigned char *)ans + (ptrdiff_t)(i - 1);

        vuint8m1_t va = __riscv_vlse8_v_u8m1(ap, (ptrdiff_t)-1, vl);
        vuint8m1_t vb = __riscv_vlse8_v_u8m1(bp, (ptrdiff_t)-1, vl);
        va = __riscv_vsub_vx_u8m1(va, (unsigned char)'0', vl);
        vb = __riscv_vsub_vx_u8m1(vb, (unsigned char)'0', vl);

        vuint8m1_t vdiff = __riscv_vsub_vv_u8m1(va, vb, vl);
        vuint8m1_t G = __riscv_vsrl_vx_u8m1(vdiff, 7, vl);

        vuint8m1_t vneg = __riscv_vrsub_vx_u8m1(vdiff, (unsigned char)0, vl);
        vuint8m1_t vor = __riscv_vor_vv_u8m1(vdiff, vneg, vl);
        vuint8m1_t vnz = __riscv_vsrl_vx_u8m1(vor, 7, vl);
        vuint8m1_t P = __riscv_vrsub_vx_u8m1(vnz, (unsigned char)1, vl);

        vuint8m1_t vzeros = __riscv_vmv_v_x_u8m1(0, vl);
        vuint8m1_t vones = __riscv_vmv_v_x_u8m1(1, vl);
        for (size_t offset = 1; offset < vl; offset <<= 1) {
            vuint8m1_t g_shift = __riscv_vslideup_vx_u8m1(vzeros, G, offset, vl);
            vuint8m1_t p_shift = __riscv_vslideup_vx_u8m1(vones, P, offset, vl);

            vuint8m1_t t = __riscv_vand_vv_u8m1(P, g_shift, vl);
            G = __riscv_vor_vv_u8m1(G, t, vl);
            P = __riscv_vand_vv_u8m1(P, p_shift, vl);
        }

        vuint8m1_t Bout = down ? __riscv_vor_vv_u8m1(G, P, vl) : G;
        vuint8m1_t Bin = __riscv_vslide1up_vx_u8m1(Bout, (unsigned char)down, vl);

        vuint8m1_t Bout10 = __riscv_vmul_vx_u8m1(Bout, (unsigned char)10, vl);
        vuint8m1_t a_plus = __riscv_vadd_vv_u8m1(va, Bout10, vl);
        vuint8m1_t b_plus = __riscv_vadd_vv_u8m1(vb, Bin, vl);
        vuint8m1_t res = __riscv_vsub_vv_u8m1(a_plus, b_plus, vl);
        res = __riscv_vadd_vx_u8m1(res, (unsigned char)'0', vl);
        __riscv_vsse8_v_u8m1(op, (ptrdiff_t)-1, res, vl);

        unsigned char tmp[64];
        __riscv_vse8_v_u8m1(tmp, Bout, vl);
        down = (int)tmp[vl - 1];

        i -= (int)vl;
    }

    ans[dc] = '\0';
    return ans;
}
