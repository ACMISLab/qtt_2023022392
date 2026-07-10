/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6900
 * Dataset record id: teacher::codenet_7da9ecc82035c19a_simple_seed::grounded_direct_v1
 * sample_id: codenet_7da9ecc82035c19a_simple_seed
 * split: val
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
int Zen_Re_Kkyo(const unsigned char *grid, const unsigned char *flip, int r, int c) {
    int sum = 0;
    for (int i = 0; i < c; ++i) {
        int ones = 0;
        for (int j = 0; j < r; ++j) {
            int v = grid[j * c + i] ^ (flip[j] & 1);
            ones += (v != 0);
        }
        if (ones < r - ones) {
            ones = r - ones;
        }
        sum += ones;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int Zen_Re_Kkyo(const unsigned char *grid, const unsigned char *flip, int r, int c)
{
    if (r <= 0 || c <= 0) {
        return 0;
    }

    uint32_t col_counts[c];

    for (int i = 0; i < c;) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(c - i));
        vuint32m4_t z = __riscv_vmv_v_x_u32m4(0, vl);
        __riscv_vse32_v_u32m4(col_counts + i, z, vl);
        i += (int)vl;
    }

    for (int j = 0; j < r; ++j) {
        uint8_t fb = (uint8_t)(flip[j] & 1u);
        const uint8_t *row = (const uint8_t *)grid + (size_t)j * (size_t)c;

        for (int i = 0; i < c;) {
            size_t vl8 = __riscv_vsetvl_e8m1((size_t)(c - i));
            vuint8m1_t v = __riscv_vle8_v_u8m1(row + i, vl8);
            v = __riscv_vxor_vx_u8m1(v, fb, vl8);

            vbool8_t nz = __riscv_vmsne_vx_u8m1_b8(v, 0, vl8);
            vuint8m1_t zero8 = __riscv_vmv_v_x_u8m1(0, vl8);
            vuint8m1_t ones8 = __riscv_vmerge_vxm_u8m1(zero8, 1, nz, vl8);

            vuint16m2_t ones16 = __riscv_vwaddu_vx_u16m2(ones8, 0, vl8);
            vuint32m4_t ones32 = __riscv_vwaddu_vx_u32m4(ones16, 0, vl8);

            size_t vl32 = __riscv_vsetvl_e32m4(vl8);
            vuint32m4_t cnt = __riscv_vle32_v_u32m4(col_counts + i, vl32);
            cnt = __riscv_vadd_vv_u32m4(cnt, ones32, vl32);
            __riscv_vse32_v_u32m4(col_counts + i, cnt, vl32);

            i += (int)vl8;
        }
    }

    size_t vlmax = __riscv_vsetvl_e32m4((size_t)c);
    vuint32m4_t vacc = __riscv_vmv_v_x_u32m4(0, vlmax);

    for (int i = 0; i < c;) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(c - i));
        vuint32m4_t ones = __riscv_vle32_v_u32m4(col_counts + i, vl);
        vuint32m4_t vr = __riscv_vmv_v_x_u32m4((uint32_t)r, vl);
        vuint32m4_t other = __riscv_vsub_vv_u32m4(vr, ones, vl);
        vuint32m4_t best = __riscv_vmaxu_vv_u32m4(ones, other, vl);
        vacc = __riscv_vadd_vv_u32m4(vacc, best, vl);
        i += (int)vl;
    }

    __riscv_vsetvl_e32m4(vlmax);
    vuint32m1_t z = __riscv_vmv_v_x_u32m1(0, 1);
    vuint32m1_t red = __riscv_vredsum_vs_u32m4_u32m1(vacc, z, vlmax);
    return (int)__riscv_vmv_x_s_u32m1_u32(red);
}
