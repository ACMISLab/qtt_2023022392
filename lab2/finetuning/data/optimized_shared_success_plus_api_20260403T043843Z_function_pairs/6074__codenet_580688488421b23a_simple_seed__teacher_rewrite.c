/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6074
 * Dataset record id: teacher::codenet_580688488421b23a_simple_seed::whitelist_strict_v1
 * sample_id: codenet_580688488421b23a_simple_seed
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
int count(int c, int r, const int se[], const int fl[], int se2[]) {
    int res = 0;
    for (int i = 0; i < c; i++) {
        int r2 = 0;
        for (int j = 0; j < r; j++) {
            int idx = i * r + j;
            se2[idx] = (se[idx] + fl[j]) % 2;
            if (se2[idx] == 1) {
                r2++;
            }
        }
        if (r2 >= (r + 1) / 2) {
            res += r2;
        } else {
            res += r - r2;
        }
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count(int c, int r, const int se[], const int fl[], int se2[])
{
    int res = 0;
    if (c <= 0 || r <= 0) {
        return 0;
    }

    const int half = (r + 1) / 2;
    const size_t r_sz = (size_t)r;
    const size_t vl = __riscv_vsetvl_e32m1(r_sz);

    vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    for (int i = 0; i < c; i++) {
        int base = i * r;
        vint32m1_t vcount = vzero;

        size_t j = 0;
        for (; j + vl <= r_sz; j += vl) {
            vint32m1_t vse = __riscv_vle32_v_i32m1((const int32_t *)(se + base + (int)j), vl);
            vint32m1_t vfl = __riscv_vle32_v_i32m1((const int32_t *)(fl + (int)j), vl);
            vint32m1_t vsum = __riscv_vadd_vv_i32m1(vse, vfl, vl);

            vint32m1_t vdiv2 = __riscv_vdiv_vx_i32m1(vsum, 2, vl);
            vint32m1_t vmul2 = __riscv_vmul_vx_i32m1(vdiv2, 2, vl);
            vint32m1_t vrem = __riscv_vsub_vv_i32m1(vsum, vmul2, vl);

            __riscv_vse32_v_i32m1((int32_t *)(se2 + base + (int)j), vrem, vl);

            vbool32_t m_one = __riscv_vmseq_vx_i32m1_b32(vrem, 1, vl);
            vint32m1_t vinc = __riscv_vmerge_vvm_i32m1(vzero, vone, m_one, vl);
            vcount = __riscv_vadd_vv_i32m1(vcount, vinc, vl);
        }

        int r2 = 0;
        {
            vint32m1_t vacc0 = __riscv_vmv_v_x_i32m1(0, 1);
            vint32m1_t vsumcnt = __riscv_vredsum_vs_i32m1_i32m1(vcount, vacc0, vl);
            __riscv_vse32_v_i32m1((int32_t *)&r2, vsumcnt, 1);
        }

        for (; j < r_sz; ++j) {
            int idx = base + (int)j;
            int v = (se[idx] + fl[(int)j]) % 2;
            se2[idx] = v;
            if (v == 1) {
                ++r2;
            }
        }

        if (r2 >= half) {
            res += r2;
        } else {
            res += r - r2;
        }
    }
    return res;
}
