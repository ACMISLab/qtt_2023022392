/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0814
 * Dataset record id: teacher::codenet_122753ae64d5e60f_simple_seed::grounded_direct_v1
 * sample_id: codenet_122753ae64d5e60f_simple_seed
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
int find_right_match(const int *ls, int n, int x) {
    int l = 0;
    int r = n;
    int right = 0;
    while (l < r) {
        if (l + 1 == r) {
            if (ls[l] == x) right = r;
            else if (ls[r] == x) right = r + 1;
            else return 0;
            break;
        }
        int m = (l + r) / 2;
        if (ls[m] <= x) {
            l = m;
        } else {
            r = m;
        }
    }
    return right;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_right_match(const int *ls, int n, int x)
{
    if (n <= 0) return 0;

    const int32_t *p = (const int32_t *)ls;
    const size_t un = (size_t)n;

    size_t i = 0;
    const size_t vlmax = __riscv_vsetvl_e32m1(un);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vuint32m1_t vmax = __riscv_vmv_v_x_u32m1(0, vlmax);

    while (i < un) {
        const size_t vl = __riscv_vsetvl_e32m1(un - i);

        const vint32m1_t v = __riscv_vle32_v_i32m1(p + i, vl);
        const vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(v, x, vl);

        const vuint32m1_t idx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i + 1u, vl);
        const vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vl);
        const vuint32m1_t cand = __riscv_vmerge_vvm_u32m1(vzero, idx, meq, vl);

        vmax = __riscv_vmaxu_vv_u32m1(vmax, cand, vl);
        i += vl;
    }

    const vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vlmax);
    const vuint32m1_t vred = __riscv_vredmaxu_vs_u32m1_u32m1(vmax, vzero, vlmax);
    return (int)__riscv_vmv_x_s_u32m1_u32(vred);
}
