/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1191
 * Dataset record id: teacher::codenet_2a8b5867596d9c49_simple_seed::grounded_direct_v1
 * sample_id: codenet_2a8b5867596d9c49_simple_seed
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
void remove_ts(int *restrict ts, int W, int y, int x0, int *restrict score) {
    int base = y * W;
    int c = ts[base + x0];
    int active = 1;

    for (int x = x0; x < W; ++x) {
        int idx = base + x;
        int v = ts[idx];
        int match = active & (v == c);
        *score += match ? v : 0;
        ts[idx] = match ? 0 : v;
        active = match;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void remove_ts(int *restrict ts, int W, int y, int x0, int *restrict score)
{
    int base = y * W;
    int *p = ts + base + x0;
    int c = *p;
    size_t n = (size_t)(W - x0);

    size_t vlmax = __riscv_vsetvl_e32m1(n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    while (n) {
        size_t vl = __riscv_vsetvl_e32m1(n);
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)p, vl);
        vbool32_t m_ne = __riscv_vmsne_vx_i32m1_b32(v, c, vl);
        long first_ne = __riscv_vfirst_m_b32(m_ne, vl);
        if (first_ne < 0) {
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)p, z, vl);
            p += vl;
            n -= vl;
            continue;
        }

        size_t k = (size_t)first_ne;
        if (k) {
            vacc = __riscv_vadd_vv_i32m1(vacc, v, k);
            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, k);
            __riscv_vse32_v_i32m1((int32_t *)p, z, k);
        }
        break;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t tmp[1];
    __riscv_vse32_v_i32m1(tmp, vred, 1);
    *score += (int)tmp[0];
}
