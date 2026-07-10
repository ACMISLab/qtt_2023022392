/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4935
 * Dataset record id: teacher::codenet_c12d7f1e99c42dac_simple_seed::grounded_direct_v1
 * sample_id: codenet_c12d7f1e99c42dac_simple_seed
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
int clear_multiples_pass(int *p, int n, int base) {
    if (base <= 0 || base >= n) {
        return 0;
    }
    int j = base + base;
    int cleared = 0;
    while (j < n) {
        int v = p[j];
        p[j] = 0;
        cleared += (v != 0);
        j += base;
    }
    return cleared;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int clear_multiples_pass(int *p, int n, int base)
{
    if (base <= 0 || base >= n) {
        return 0;
    }

    int start = base + base;
    if (start >= n) {
        return 0;
    }

    int count = (n - start + base - 1) / base;
    ptrdiff_t stride_bytes = (ptrdiff_t)base * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vacc = vzero;

    for (int idx = 0; idx < count; idx += (int)vlmax) {
        int rem = count - idx;
        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned int)rem, vlmax);

        int *base_ptr = p + start + (ptrdiff_t)idx * (ptrdiff_t)base;
        vint32m1_t v = __riscv_vlse32_v_i32m1_m(m, base_ptr, stride_bytes, vlmax);
        v = __riscv_vmerge_vvm_i32m1(vzero, v, m, vlmax);

        vbool32_t nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vlmax);
        vint32m1_t inc = __riscv_vmerge_vxm_i32m1(vzero, 1, nz, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, inc, vlmax);

        __riscv_vsse32_v_i32m1_m(m, base_ptr, stride_bytes, vzero, vlmax);
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
