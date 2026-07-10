/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2039
 * Dataset record id: teacher::codenet_497caf3f24855cca_simple_seed::grounded_direct_v1
 * sample_id: codenet_497caf3f24855cca_simple_seed
 * split: train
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
int f(int n, int m, int c, const int *p) {
    int rec = 5;
    if (n < 10) {
        int v = c + n / 4 + n % 4;
        return v < 5 ? v : 5;
    }
    int limit = n;
    if (c < 4) {
        limit = n / (4 - c);
    }
    for (int i = 0; i < n; ++i) {
        int x = p[i];
        int cand = n - x;
        if (x >= limit && x <= m && cand < rec) {
            rec = cand;
        }
    }
    return rec;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int f(int n, int m, int c, const int *p)
{
    int rec = 5;
    if (n < 10) {
        int v = c + n / 4 + n % 4;
        return v < 5 ? v : 5;
    }

    int limit = n;
    if (c < 4) {
        limit = n / (4 - c);
    }

    const int32_t vmax_s = (int32_t)0x7fffffff;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    int chunk = (int)vlmax;
    int vec_end = n - (n % chunk);

    vint32m1_t vmax = __riscv_vmv_v_x_i32m1(vmax_s, vlmax);
    vint32m1_t vmin = vmax;
    vint32m1_t vn = __riscv_vmv_v_x_i32m1((int32_t)n, vlmax);

    for (int i = 0; i < vec_end; i += chunk) {
        vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(p + i), vlmax);

        vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(vx, (int32_t)limit, vlmax);
        vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(vx, (int32_t)m, vlmax);
        vbool32_t m_in = __riscv_vmand_mm_b32(m_ge, m_le, vlmax);

        vint32m1_t vcand = __riscv_vsub_vv_i32m1(vn, vx, vlmax);
        vint32m1_t vsel = __riscv_vmerge_vvm_i32m1(vmax, vcand, m_in, vlmax);
        vmin = __riscv_vmin_vv_i32m1(vmin, vsel, vlmax);
    }

    vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vmin, vmax, vlmax);
    int best = __riscv_vmv_x_s_i32m1_i32(vred);
    if (best < rec) {
        rec = best;
    }

    for (int i = vec_end; i < n; ++i) {
        int x = p[i];
        int cand = n - x;
        if (x >= limit && x <= m && cand < rec) {
            rec = cand;
        }
    }

    return rec;
}
