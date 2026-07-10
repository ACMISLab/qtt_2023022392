/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5986
 * Dataset record id: teacher::codenet_16ff7fd42e13581a_simple_seed::whitelist_strict_v1
 * sample_id: codenet_16ff7fd42e13581a_simple_seed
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
void init_level_cells(int n, int m, int k, char *map, int *d) {
    int total = n * m;
    for (int idx = 0; idx < total; ++idx) {
        char cell = map[idx];
        d[idx] = 1000000000;
        if ((k == 0 && cell == 'S') || cell == (char)('0' + k)) {
            d[idx] = 0;
            map[idx] = '.';
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_level_cells(int n, int m, int k, char *map, int *d)
{
    int total = n * m;
    if (total <= 0) {
        return;
    }

    uint8_t *map_u8 = (uint8_t *)map;
    int32_t *d32 = (int32_t *)d;

    unsigned char digitc = (unsigned char)(char)('0' + k);
    unsigned char sc = (unsigned char)'S';

    for (int i = 0; i < total; ) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(total - i));

        vint32m4_t vinit = __riscv_vmv_v_x_i32m4(1000000000, vl);
        __riscv_vse32_v_i32m4(d32 + i, vinit, vl);

        vuint8m1_t vcell8 = __riscv_vle8_v_u8m1(map_u8 + i, vl);
        vuint32m4_t vcell32 = __riscv_vzext_vf4_u32m4(vcell8, vl);

        vbool8_t mdigit = __riscv_vmseq_vx_u32m4_b8(vcell32, (uint32_t)digitc, vl);
        vbool8_t m = mdigit;
        if (k == 0) {
            vbool8_t ms = __riscv_vmseq_vx_u32m4_b8(vcell32, (uint32_t)sc, vl);
            m = __riscv_vmor_mm_b8(mdigit, ms, vl);
        }

        vint32m4_t vzero32 = __riscv_vmv_v_x_i32m4(0, vl);
        __riscv_vse32_v_i32m4_m(m, d32 + i, vzero32, vl);

        vuint8m1_t vdot = __riscv_vmv_v_x_u8m1((uint8_t)'.', vl);
        __riscv_vse8_v_u8m1_m(m, map_u8 + i, vdot, vl);

        i += (int)vl;
    }
}
