/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6810
 * Dataset record id: teacher::codenet_55c7b4dbf479bfe1_simple_seed::grounded_direct_v1
 * sample_id: codenet_55c7b4dbf479bfe1_simple_seed
 * split: val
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
int decode_simple_pairs(const char *str, int n, const int *units_map) {
    int res = 0;
    for (int i = 0; i + 1 < n; i += 2) {
        res += (str[i] - '0') * units_map[(unsigned char)str[i + 1]];
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int decode_simple_pairs(const char *str, int n, const int *units_map)
{
    if (n <= 1) {
        return 0;
    }

    const unsigned char *s = (const unsigned char *)str;
    const unsigned long vlacc = __riscv_vsetvl_e32m4((unsigned long)(n >> 1));
    vint32m4_t vacc = __riscv_vmv_v_x_i32m4(0, vlacc);

    unsigned long p = 0;
    const unsigned long pairs = (unsigned long)(n >> 1);
    while (p < pairs) {
        const unsigned long vl = __riscv_vsetvl_e32m4(pairs - p);

        vint8m1_t vdig_c = __riscv_vlse8_v_i8m1((const int8_t *)(s + (p << 1)), 2, vl);
        vint32m4_t vdig = __riscv_vsext_vf4_i32m4(vdig_c, vl);
        vdig = __riscv_vsub_vx_i32m4(vdig, (int)'0', vl);

        vuint8m1_t vidx_c = __riscv_vlse8_v_u8m1(s + (p << 1) + 1, 2, vl);
        vuint32m4_t vidx = __riscv_vzext_vf4_u32m4(vidx_c, vl);
        vuint32m4_t voff = __riscv_vsll_vx_u32m4(vidx, 2, vl);
        vint32m4_t vmap = __riscv_vloxei32_v_i32m4((const int32_t *)units_map, voff, vl);

        vint32m4_t vprod = __riscv_vmul_vv_i32m4(vmap, vdig, vl);
        vacc = __riscv_vadd_vv_i32m4(vacc, vprod, vl);

        p += vl;
    }

    const unsigned long vl1 = __riscv_vsetvl_e32m1(1);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl1);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m4_i32m1(vacc, vzero, vlacc);

    int out = 0;
    __riscv_vse32_v_i32m1(&out, vsum, vl1);
    return out;
}
