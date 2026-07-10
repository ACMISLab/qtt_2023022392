/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1677
 * Dataset record id: teacher::codenet_3bd124be3f439176_simple_seed::grounded_direct_v1
 * sample_id: codenet_3bd124be3f439176_simple_seed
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
int mire(int y, int m, int d, const int *arr, int n){
    int ans = (999 - y) * 10 * 20;
    int sumy = 0;
    for(int i = 0; i < n; ++i){
        int t = arr[i] + y + i;
        sumy += (t % 3 != 0);
    }
    ans -= sumy * 5;
    ans += m + d;
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mire(int y, int m, int d, const int *arr, int n)
{
    int ans = (999 - y) * 200;

    int sumy = 0;
    if (n > 0) {
        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
        const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);

        vint32m1_t vacc = vzero;

        size_t off = 0;
        for (; off + vlmax <= (size_t)n; off += vlmax) {
            vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(arr + off), vlmax);
            vint32m1_t vi = __riscv_vadd_vx_i32m1(__riscv_vreinterpret_v_u32m1_i32m1(vid), (int32_t)off, vlmax);

            vint32m1_t vt = __riscv_vadd_vx_i32m1(va, (int32_t)y, vlmax);
            vt = __riscv_vadd_vv_i32m1(vt, vi, vlmax);

            vint32m1_t r = __riscv_vrem_vx_i32m1(vt, 3, vlmax);
            vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(r, 0, vlmax);
            vacc = __riscv_vadd_vv_i32m1_m(m_nz, vacc, vone, vlmax);
        }

        const size_t tail = (size_t)n - off;
        if (tail) {
            vbool32_t m_valid = __riscv_vmsltu_vx_u32m1_b32(vid, tail, vlmax);
            vint32m1_t va = __riscv_vle32_v_i32m1_m(m_valid, (const int32_t *)(arr + off), vlmax);
            vint32m1_t vi = __riscv_vadd_vx_i32m1(__riscv_vreinterpret_v_u32m1_i32m1(vid), (int32_t)off, vlmax);

            vint32m1_t vt = __riscv_vadd_vx_i32m1(va, (int32_t)y, vlmax);
            vt = __riscv_vadd_vv_i32m1(vt, vi, vlmax);

            vint32m1_t r = __riscv_vrem_vx_i32m1(vt, 3, vlmax);
            vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(r, 0, vlmax);
            vbool32_t m = __riscv_vmand_mm_b32(m_valid, m_nz, vlmax);
            vacc = __riscv_vadd_vv_i32m1_m(m, vacc, vone, vlmax);
        }

        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        int32_t reduced = 0;
        __riscv_vse32_v_i32m1(&reduced, vred, 1);
        sumy = (int)reduced;
    }

    ans -= sumy * 5;
    ans += m + d;
    return ans;
}
