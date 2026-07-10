/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1547
 * Dataset record id: teacher::codenet_3754a8ebb14c420d_simple_seed::grounded_direct_v1
 * sample_id: codenet_3754a8ebb14c420d_simple_seed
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
int compute_seed_simple(const int *arr, int m, int y, int d) {
    int res = 0;
    for (int i = 1; i < m; ++i) {
        int v = *(arr + i);
        res += (v % 3 != 0) ? 195 : 200;
        res += (y % 3 != 0 && i % 2 == 0) ? 19 : 20;
    }
    return res + d - 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_seed_simple(const int *arr, int m, int y, int d)
{
    if (m <= 1) {
        return d - 1;
    }

    const int count = m - 1;
    const int y_cond = ((y % 3) != 0);

    int res = count * 220;
    if (y_cond) {
        res -= (count / 2);
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t vones = __riscv_vmv_v_x_i32m1(1, vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    const int32_t *p = (const int32_t *)(arr + 1);
    const size_t len = (size_t)count;
    size_t off = 0;

    vint32m1_t vacc = vzero;
    for (; off + vlmax <= len; off += vlmax) {
        vint32m1_t v = __riscv_vle32_v_i32m1(p + off, vlmax);
        vint32m1_t r = __riscv_vrem_vx_i32m1(v, 3, vlmax);
        vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(r, 0, vlmax);
        vacc = __riscv_vadd_vv_i32m1_m(m_nz, vacc, vones, vlmax);
    }

    const size_t tail = len - off;
    if (tail) {
        vbool32_t m_valid = __riscv_vmsltu_vx_u32m1_b32(vid, tail, vlmax);
        vint32m1_t v = __riscv_vle32_v_i32m1_m(m_valid, p + off, vlmax);
        vint32m1_t r = __riscv_vrem_vx_i32m1(v, 3, vlmax);
        vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(r, 0, vlmax);
        vbool32_t m = __riscv_vmand_mm_b32(m_valid, m_nz, vlmax);
        vacc = __riscv_vadd_vv_i32m1_m(m, vacc, vones, vlmax);
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t notdiv3 = 0;
    __riscv_vse32_v_i32m1(&notdiv3, vred, 1);

    res -= 5 * (int)notdiv3;
    return res + d - 1;
}
