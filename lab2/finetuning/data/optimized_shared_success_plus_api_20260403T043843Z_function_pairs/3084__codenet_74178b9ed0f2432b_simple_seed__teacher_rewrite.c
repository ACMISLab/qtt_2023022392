/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3084
 * Dataset record id: teacher::codenet_74178b9ed0f2432b_simple_seed::grounded_direct_v1
 * sample_id: codenet_74178b9ed0f2432b_simple_seed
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
int simple_seed_score(const unsigned char *O, int R, int C, unsigned long long patt) {
    int res = 0;
    for (int i = 0; i < C; i++) {
        int cnt = 0;
        for (int j = 0; j < R; j++) {
            int expected = ((patt & (1ull << j)) != 0ull) ? 1 : 0;
            if ((int)O[j * C + i] != expected) {
                ++cnt;
            }
        }
        res += (cnt > (R - cnt)) ? cnt : (R - cnt);
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_score(const unsigned char *O, int R, int C, unsigned long long patt)
{
    if (R <= 0 || C <= 0) return 0;

    size_t Rsz = (size_t)R;
    ptrdiff_t stride = (ptrdiff_t)C;

    uint8_t expected[R];
    for (int j = 0; j < R; ++j) {
        unsigned int bit = (unsigned int)j & 63u;
        expected[j] = (uint8_t)((patt >> bit) & 1ull);
    }

    size_t vl = __riscv_vsetvl_e8m1(Rsz);
    vuint8m1_t vzero8 = __riscv_vmv_v_x_u8m1((uint8_t)0, vl);
    vuint32m1_t vzero32 = __riscv_vmv_v_x_u32m1((uint32_t)0, 1);

    int res = 0;
    for (int i = 0; i < C; i++) {
        vuint32m4_t vacc = __riscv_vmv_v_x_u32m4((uint32_t)0, vl);
        size_t j = 0;

        for (; j + vl <= Rsz; j += vl) {
            const uint8_t *base = (const uint8_t *)O + j * (size_t)C + (size_t)i;
            vuint8m1_t vsrc = __riscv_vlse8_v_u8m1(base, stride, vl);
            vuint8m1_t vexp = __riscv_vle8_v_u8m1(expected + j, vl);

            vbool8_t mm = __riscv_vmsne_vv_u8m1_b8(vsrc, vexp, vl);
            vuint8m1_t vmis = __riscv_vmerge_vxm_u8m1(vzero8, (uint8_t)1, mm, vl);
            vuint32m4_t v32 = __riscv_vzext_vf4_u32m4(vmis, vl);
            vacc = __riscv_vadd_vv_u32m4(vacc, v32, vl);
        }

        vuint32m1_t vred = __riscv_vredsum_vs_u32m4_u32m1(vacc, vzero32, vl);
        int cnt = (int)__riscv_vmv_x_s_u32m1_u32(vred);

        for (; j < Rsz; ++j) {
            cnt += ((const uint8_t *)O)[j * (size_t)C + (size_t)i] != expected[j];
        }

        int other = R - cnt;
        res += (cnt > other) ? cnt : other;
    }

    return res;
}
